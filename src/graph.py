from typing import Dict, List
from langgraph.graph import StateGraph, END, START
from langchain_core.messages import HumanMessage, AIMessage
from agent import *
from langchain_core.runnables import RunnableConfig
from config import Configuration

import json 

from search import cache_search
from utils import *
from prompt import *
from state import *
from schema import *
import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

def count_tokens(text):
    return len(encoding.encode(text))

def wide_search_node(state: OverallState, config: RunnableConfig) -> OverallState:
    configurable = Configuration.from_runnable_config(config)

    agent = get_auxiliary_agent(configurable)
    search_intent = state["search_intent"][-1]
    
    valid_web_pages = []
    used_sub_queries = set()
    
    sub_queries = _generate_sub_queries(agent, configurable, search_intent, state)
    used_sub_queries.update(sub_queries)
    
    if configurable.use_cache_search:
        cache_search_results = cache_search(sub_queries, configurable.search_index, configurable.cache_search_url, configurable.search_topk)
    if configurable.use_web_search:
        web_search_results = web_search(sub_queries, configurable.search_index, configurable.search_api_url, configurable.search_topk)
    else:
        cache_search_results = []
        web_search_results = []

    merged_search_results = merge_search_results(cache_search_results, web_search_results)

    if configurable.print_process:
        print(f"Processing {len(merged_search_results)} search results")
    
    valid_web_pages.extend(_process_search_results(agent, configurable, search_intent, state, merged_search_results))
    
    for diffuse_round in range(configurable.max_diffuse_times):

        if configurable.print_process:
            print_color(f"Diffusion round {diffuse_round + 1}", bcolors.OKGREEN)
        
        if valid_web_pages:
            is_complete, additional_queries = _assess_search_completeness(agent, configurable, search_intent, valid_web_pages, used_sub_queries, state)
            
            if is_complete or diffuse_round == configurable.max_diffuse_times - 1:
                break
            
            unused_queries = [q for q in additional_queries if q not in used_sub_queries]
            if not unused_queries:
                break
                
            next_queries = unused_queries
            used_sub_queries.update(next_queries)
            
            if configurable.use_cache_search:
                additional_cache_search_results = cache_search(
                    next_queries, configurable.search_index, configurable.cache_search_url, configurable.search_topk)
            if configurable.use_web_search:
                additional_web_search_results = web_search(next_queries, configurable.search_index, configurable.search_api_url, configurable.search_topk)
            else:
                additional_cache_search_results = []
                additional_web_search_results = []

            additional_merged_results = merge_search_results(additional_cache_search_results, additional_web_search_results)
            
            new_urls = {url: content for url, content in additional_merged_results.items() 
                       if url not in merged_search_results}
            
            if new_urls:
                merged_search_results.update(new_urls)
                valid_web_pages.extend(_process_search_results(agent, configurable, search_intent, state, new_urls))


    return {
        "valid_web_pages": [valid_web_pages], 
        "sub_queries": list(used_sub_queries), 
        "num_web_retrieved": len(merged_search_results), 
        "num_web_browsed": len(valid_web_pages), 
        "num_sub_queries": len(used_sub_queries)
        }


def _generate_sub_queries(agent, configurable, search_intent, state):
    prompt = get_subquery_prompt(search_intent)

    state["token_stats"]["data_processing"]["input"] += count_tokens(prompt)
    response_content = stream_completion(
        agent, 
        configurable.auxiliary_model, 
        stream=False,
        schema=sub_queries_schema,
        prompt=prompt,
        max_tokens=1024,
        note="subquery generating: " if configurable.print_process else None)
    
    state["token_stats"]["data_processing"]["output"] += count_tokens(response_content)

    return json.loads(response_content)["content"]


def _assess_relevance(agent, configurable, search_intent, search_results, state):
    relevance_prompts = []
    urls = list(search_results.keys())
    
    for url, web_page_content in search_results.items():
        summary = web_page_content.get('summary', web_page_content.get('content', ''))
        prompt = get_relevance_assessment_prompt(search_intent, summary)
        prompt = qwen_no_think_template.format(prompt=prompt)

        state["token_stats"]["data_processing"]["input"] += count_tokens(prompt)
        relevance_prompts.append(prompt)
    
    if not relevance_prompts:
        return {}
    
    relevance_assessments = batch_completion(
        agent,
        configurable.get_auxiliary_agent,
        relevance_prompts,
        max_tokens=512,
        schema=relevance_assessment_schema
    )

    relevant_pages = {}
    for i, (url, web_page_content) in enumerate(search_results.items()):
        state["token_stats"]["data_processing"]["input"] += count_tokens(relevance_assessments[i])
        assessment = json.loads(relevance_assessments[i])
        if assessment["relevant"]:
            relevant_pages[url] = web_page_content
    
    return relevant_pages


def _refine_evidence(agent, configurable, search_intent, state, relevant_pages):
    refined_evidence_prompts = []
    urls = list(relevant_pages.keys())
    
    for web_page_content in relevant_pages.values():
        prompt = get_webpage_to_reasonchain_instruction(search_intent, state["messages"][-1].content, web_page_content)
        prompt = qwen_no_think_template.format(prompt=prompt)
        state["token_stats"]["data_processing"]["input"] += count_tokens(prompt)
        refined_evidence_prompts.append(prompt)
    
    if not refined_evidence_prompts:
        return []
    
    refined_evidence_json = batch_completion(
        agent, 
        configurable.auxiliary_model, 
        refined_evidence_prompts,
        max_tokens=2048,
        schema=refined_evidence_schema)
    refined_evidence = []
    for evidence in refined_evidence_json:
        state["token_stats"]["data_processing"]["input"] += count_tokens(evidence)
        try:
            refined_evidence.append(json.loads(evidence)["content"])
        except Exception as e:

            refined_evidence.append(evidence.split("\"content\":"))[-1]
    
    valid_pages = []
    for i, (url, page) in enumerate(relevant_pages.items()):
        if i < len(refined_evidence) and refined_evidence[i] != "No helpful information found":
            valid_pages.append({
                "url": url,
                # "content": page.get("content", ""),
                # "summary": page.get("summary", ""),
                "refined_info": refined_evidence[i]
            })
    
    return valid_pages


def _process_search_results(agent, configurable, search_intent, state, search_results):
    relevant_pages = _assess_relevance(agent, configurable, search_intent, search_results, state)
    valid_pages = _refine_evidence(agent, configurable, search_intent, state, relevant_pages)
    
    return valid_pages


def _assess_search_completeness(agent, configurable, search_intent, valid_web_pages, used_sub_queries, state):
    refined_evidence_list = [page["refined_info"] for page in valid_web_pages]
    
    prompt = get_search_completeness_assessment_prompt(search_intent, refined_evidence_list, list(used_sub_queries))
    prompt = qwen_no_think_template.format(prompt=prompt)

    state["token_stats"]["data_processing"]["input"] += count_tokens(prompt)
    completeness_assessment = stream_completion(
        agent,
        configurable.auxiliary_model,
        prompt,
        stream=False,
        max_tokens=512,
        schema=search_completeness_assessment_schema
    )

    state["token_stats"]["data_processing"]["output"] += count_tokens(completeness_assessment)

    result = json.loads(completeness_assessment)
    if configurable.print_process:
        print(result)
    return result["satisfactory"], result["sub_queries"]

def merge_wide_search_node(state: OverallState, config: RunnableConfig) -> OverallState:
    configurable = Configuration.from_runnable_config(config)
    agent = get_auxiliary_agent(configurable)
    search_meta_info = state["valid_web_pages"][-1]
    refined_evidence = [page["refined_info"] for page in search_meta_info]
    search_intent = state["search_intent"][-1]
    original_task = state["messages"][-1].content


    prompt = get_search_summary_prompt(search_intent, refined_evidence)

    state["token_stats"]["reasoning"]["input"] += count_tokens(prompt)
    response_content = stream_completion(
        agent, 
        configurable.auxiliary_model, 
        prompt,
        max_tokens=4096,
        schema=refined_evidence_schema,
        stream=False)
    
    search_summary = json.loads(response_content)["content"]
    state["token_stats"]["reasoning"]["output"] += count_tokens(response_content)
    return {"search_summary": [search_summary]}

def integration_node(state: OverallState, config: RunnableConfig) -> OverallState:
    configurable = Configuration.from_runnable_config(config)
    agent = get_reasoning_agent(configurable) 
    task = state["messages"][-1].content
    search_intents = state["search_intent"]
    web_pages = state["valid_web_pages"]
    
    # First step: organize information
    prompt = get_information_organization_prompt(task, search_intents, web_pages)

    state["token_stats"]["reasoning"]["input"] += count_tokens(prompt)
    if configurable.print_process:
        print_color("organizing information", bcolors.BG_CYAN)
    
    organization_response = stream_completion(
        agent,
        configurable.reasoning_model
        prompt,
        stream=True if configurable.print_process else False)

    state["token_stats"]["reasoning"]["output"] += count_tokens(organization_response)

    organized_info = extract_between(organization_response, "<logic>", "</logic>")
    organized_info = organized_info.strip()
    
    # Second step: final reasoning with organized information
    search_intents = state["search_intent"]
    web_pages = state["valid_web_pages"]
    prompt = get_combined_reasoning_prompt(task, search_intents, web_pages, organized_info)
    
    if configurable.print_process:
        print_color("final reasoning", bcolors.BG_MAGENTA)

    state["token_stats"]["reasoning"]["input"] += count_tokens(prompt)
    response_content = stream_completion(
        agent,
        configurable.reasoning_model
        prompt,
        stream=True if configurable.print_process else False)

    state["token_stats"]["reasoning"]["output"] += count_tokens(response_content)

    answer = extract_between(response_content, "<answer>", "</answer>")
    answer = answer.strip()
    
    return {"predicted_answer": answer, "organized_info": organized_info}



def router_node(state: OverallState, config: RunnableConfig) -> OverallState:
    configurable = Configuration.from_runnable_config(config)
    if state["status"][-1] == "intent":
        return "wide_search"
    elif state["status"][-1] == "answer":
        return "integration"
    elif state["status"][-1] == "reach_max_search":
        return "integration"
    else:
        raise ValueError(f"invalid status: {state['status']}")
    return END

def planning_node(state: OverallState, config: RunnableConfig) -> OverallState:
    configurable = Configuration.from_runnable_config(config)
    if configurable.print_process:
        print_color(state["status"], bcolors.BG_RED)
        print_color(state["token_stats"], bcolors.BG_RED)
    
    if len(state["status"]) > 1 and state["status"][-1] == "answer":
        return {}
    if len(state["status"]) >= configurable.max_actions:
        return {"status": ["reach_max_search"]}

    agent = get_reasoning_agent(configurable)
    stop=["</intent>", "</answer>", "<|im_end|>"]

    prompt = get_planning_prompt(state["messages"][-1].content, state["search_intent"], state["search_summary"])

    state["token_stats"]["reasoning"]["input"] += count_tokens(prompt)

    response_content = stream_completion(
        agent, 
        configurable.reasoning_model,
        prompt,
        stream=True if configurable.print_process else False,
        max_tokens=30000,
        stop=stop, 
        note="reasoning response: " if configurable.print_process else None)

    state["token_stats"]["reasoning"]["output"] += count_tokens(response_content)

    if response_content.endswith("</answer>"):
        response_content = extract_between(response_content, "<answer>", "</answer>")
        return {"status": ["answer"], "initial_answer": response_content}
    elif response_content.endswith("</intent>"):
        response_content = extract_between(response_content, "<intent>", "</intent>")
        return {"status": ["intent"], "search_intent": [response_content]}
    else:
        raise ValueError(f"invalid response format: {response_content}")

def get_graph(config: Configuration):
    workflow = StateGraph(OverallState, config_schema=config)

    workflow.add_node("wide_search", wide_search_node)
    workflow.add_node("merge_wide_search", merge_wide_search_node)
    workflow.add_node("planning", planning_node)
    workflow.add_node("integration", integration_node)
    workflow.add_edge(START, "planning")
    workflow.add_conditional_edges("planning", router_node, ["wide_search", "integration"])
    workflow.add_edge("wide_search", "merge_wide_search")
    workflow.add_edge("merge_wide_search", "planning")
    workflow.add_edge("integration", END)

    app = workflow.compile()
    return app

if __name__ == "__main__":
    config = Configuration()
    g = get_graph(config)
    state = g.invoke({"messages": [HumanMessage(content="Bob was invited to participate in a game show, and he advanced to the final round. The final round offered Bob the chance to win a large sum by playing a game against the host. The host has 30 shiny prop coins, each of which is worth $1,000 if Bob manages to win them by playing the game. The host hides the coins in three different prize boxes and then shuffles their order. The only rule restricting the host's coin placement is that one box must contain at least 2 coins, and one box must contain 6 more coins than another box. In order to play, Bob must submit three guesses, one guess for the number of coins in each box. The box is then opened and the number of coins is revealed. If Bob's guess is a number greater than the number of coins in the box, Bob earns no coins. If Bob guesses a number equal to or less than the number of coins in the box, Bob wins a number of coins equal to his guess.\n\nIf Bob plays uses the optimal strategy, what's the minimum amount of money he can win from the game?")], "token_stats": {"data_processing": {"input": 0, "output": 0}, "reasoning": {"input": 0, "output": 0}}})
    print(state["predicted_answer"])
