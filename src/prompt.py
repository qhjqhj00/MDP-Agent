from typing import List

from pydantic import BaseModel

qwen_think_template = '<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n'
qwen_no_think_template = '<|im_start|>user\n{prompt}/no_think"<|im_end|>\n<|im_start|>assistant\n'

def get_summarize_webpage_prompt(web_content: str) -> str:
    """
    Generate a prompt for summarizing a web page.
    If the web page content is invalid (e.g., 404, 502, connection error, etc.),
    instruct the model to directly state that the web page is invalid.

    Args:
        web_content (str): The full content of the web page.

    Returns:
        str: The prompt instructing the model to summarize the web page or report invalidity.
    """
    return (
        f"You are given the full content of a web page below:\n\n"
        f"{web_content}\n\n"
        "Your task is to write a comprehensive summary of this page in approximately 500 words. "
        "Describe the main topic of the page, what the page is about, and include as much relevant information as possible about its contents. Do not include template information like 'This page is about...', 'The main topic of this page is...', etc. "
        "If the input page is in a language other than English, write the summary in the same language as the input. "
        "Maximize the amount of information included in the summary. "
        "If the web page content is invalid (for example, if it contains error messages such as 404, 502, connection error, not found, or similar), "
        "then directly state: 'This web page is invalid.' "
        "Output only the summary or the invalid message, without any additional explanation or commentary."
    )

def get_direct_reasoning_prompt(task: str) -> str:
    """
    Generate a prompt for direct reasoning without web search.
    The agent should analyze the task and provide a direct answer.
    
    Args:
        task (str): The question/task to be solved directly
        
    Returns:
        str: The prompt for direct reasoning
    """
    return f"""You are an intelligent reasoning assistant. Analyze the given task and provide a direct answer based on your knowledge and reasoning capabilities.

Your task is to carefully read and understand the question, then use logical reasoning, mathematical analysis, or your existing knowledge to arrive at the correct answer.
**Important**: You have a limited token budget. Avoid repetitive reasoning and provide your answer efficiently. Once you have sufficient reasoning, output your final answer without unnecessary elaboration.

Task: {task}

Analyze the task step by step if needed, then provide your final answer in the specified format.

**IMPORTANT**: Use the same language as the input task for your reasoning and answer.

Output your final answer in the following format:

<answer>
[Your direct answer to the question]
</answer>"""

def get_planning_prompt(query: str, previous_intents: list = [], search_summaries: list = []) -> str:
    """
    Generate a prompt for planning and identifying information gaps.
    The agent should analyze the query, identify knowledge gaps, and specify search intentions.
    
    Args:
        query (str): The main question/task to be solved
        previous_intents (list): Previously formulated search intentions
        search_summaries (list): List of previous search results summaries
        
    Returns:
        str: The prompt for planning and gap analysis
    """
    base_prompt = """You are an intelligent planning assistant. Analyze complex questions and identify information gaps that need targeted web searches.

Your task:
1. Analyze the question/task
2. Identify what information you have vs. what's missing
3. Determine specific factual gaps findable through web searches
4. Formulate clear search intentions

Focus on factual information suitable for web searches:
- Historical facts, dates, current events
- Statistical data, research findings
- Company info, product specs
- Geographic/demographic data
- Policies, regulations, expert opinions

Avoid searching for:
- Mathematical calculations or proofs
- Complex problem-solving requiring step-by-step analysis
- Abstract reasoning or theoretical derivations

**IMPORTANT**: Use the same language as the input task for your reasoning, search intentions, and answers.

If you have sufficient knowledge or the question requires reasoning rather than facts, provide a direct answer instead of searching.

Output Format:
Explain your reasoning, then conclude with:

<intent>
[Specific search intention - what exactly you need to find and why]
</intent>

OR if you can answer directly:

<answer>
[Complete answer based on available information]
</answer>

Only provide an answer if you're confident no additional factual information is needed, or if the question requires reasoning/calculation rather than information gathering."""

    context_section = ""
    if previous_intents:
        for i, intent, summary in zip(range(len(previous_intents)), previous_intents, search_summaries):    
            context_section += f"\nPrevious search intention {i+1}:\n{intent}\n"
            context_section += f"\nPrevious search result {i+1}:\n{summary}\n"

    if context_section:
        context_section += "\nConsider this existing information when identifying what additional information is still needed. Avoid repeating the same search intention.\n"

    task_section = f"\nCurrent question/task: {query}\n\nPlease analyze this question and identify the specific information gaps that need to be addressed through targeted searches."

    return base_prompt + context_section + task_section
    
def get_subquery_prompt(search_intent: str) -> str:
    """Generate prompt for creating sub-queries based on a search intent"""
    return f"""You are a helpful assistant that can break down search intentions into specific, actionable sub-queries.

Your task is to:
1. Analyze the given search intention
2. Break it down into multiple specific sub-queries that would help obtain the expected information
3. Create focused, searchable queries that cover different aspects of the search intent
4. Return the response in JSON format

Guidelines for creating sub-queries:
- Each sub-query should be atomic and focused on a specific aspect
- Write Google-style search queries that are concise and effective 
- Cover different angles or dimensions of the original search intent
- Use specific terms and avoid overly broad queries
- Ensure queries are complementary and don't duplicate information
- Consider temporal, geographical, or categorical variations when relevant
- Write queries in the same language as the search intent
- The sub-queries must maintain the same language as the search intent

You must respond in JSON format:
{{
    "content": ["sub_query1", "sub_query2", "sub_query3", ...]
}}

Examples:

Search intent: "Find information about renewable energy policies in Europe"
Response:
{{
    "content": ["European renewable energy policies 2024", "EU green energy regulations", "solar wind power incentives Europe", "European climate policy updates"]
}}

Search intent: "Research current AI safety developments and concerns"
Response:
{{
    "content": ["AI safety research 2024", "artificial intelligence alignment problems", "AI risk mitigation strategies", "machine learning safety guidelines"]
}}

Current search intent: {search_intent}

Please generate appropriate sub-queries for this search intention."""


def get_webpage_to_reasonchain_instruction(search_intent: str, original_task: str, document: str) -> str:
    return f"""Your task is to extract factual evidence from a web page to support a larger reasoning process.

Instructions:
1. Carefully read the provided web page content.
2. Extract only objective, verifiable, and relevant facts, data, or conclusions that directly address the search intent, or original task.
3. Ignore any subjective opinions, irrelevant content, or information not directly useful for advancing the reasoning chain.
4. If you find no helpful information, reply in JSON format: {{"content": "No helpful information found"}}
5. If helpful information is found, output it in the following JSON format:
{{"content": "(Concise, factual information extracted from the page, with clear indication of its relevance to the search intent, or original task)"}}

Guidelines:
- Focus on facts, statistics, primary data, names, dates, or directly cited details.
- Do not paraphrase or interpret—extract and synthesize only factual, relevant content.
- Include information only if it fills a gap or advances the prior reasoning.
- Always output content in JSON format with "content" field.
- Prioritize information that directly answers the sub-query, but also consider content relevant to the broader search intent and original task.
- Output language must match the language of the original task

Context:
- Search intent (expected information for current step): {search_intent}
- Original task (overall goal): {original_task}
- Web page content: {document}

Your output must be valid JSON format:
- Either {{"content": "(factual information)"}} if helpful content found, directly relevant to search intent, or original task
- Or {{"content": "No helpful information found"}} if nothing meets the above criteria
"""

def get_search_summary_prompt(search_intent: str, refined_evidence: list[str]) -> str:
    evidence_text = "\n\n".join([f"Evidence {i+1}: {evidence}" for i, evidence in enumerate(refined_evidence)])
    
    return f"""Your task is to synthesize and summarize search results into a coherent information summary.

Instructions:
1. Review the search intent and all provided evidence pieces
2. Synthesize the evidence into a logical, coherent summary
3. Organize information by themes, relationships, or chronological order as appropriate
4. Remove redundant information and highlight key findings
5. Present the summary starting with "Through web search, for the information intent [search_intent], found [summary of key findings]"
6. Output the summary in JSON format with "content" field

Guidelines:
- Focus on factual information and verifiable data
- Organize information logically (by topic, importance, chronology, etc.)
- Highlight connections and relationships between different pieces of evidence
- Maintain objectivity and avoid speculation
- Include specific details, numbers, dates, and sources when available
- Ensure the summary directly addresses the search intent
- Output language must match the language of the search intent

Search Intent: {search_intent}

Evidence Collected:
{evidence_text}

Please provide a comprehensive summary that synthesizes this evidence into a coherent narrative addressing the search intent. Start with "Through web search, for the information intent '{search_intent}', found..." and continue with a well-organized summary of the key findings.

Output format: {{"content": "Through web search, for the information intent '{search_intent}', found [your synthesized summary here]"}}"""


def get_relevance_assessment_prompt(search_intent: str, webpage_summary: str) -> str:
    """
    Generate a prompt for assessing whether a webpage summary is relevant to a search intent.
    
    Args:
        search_intent (str): The specific information being searched for
        webpage_summary (str): Summary of the webpage content
        
    Returns:
        str: The prompt for relevance assessment
    """
    return f"""Your task is to assess whether a webpage's content is relevant to a specific search intent.

You will be given:
1. A search intent - what specific information is being sought
2. A webpage summary - an overview of what the webpage contains

Your job is to determine if this webpage could potentially contain information that is valuable for the search intent. Consider:
- Does the webpage topic relate to the search intent?
- Could the webpage contain facts, data, or details that help answer the search intent?
- Is there potential overlap between what's being searched for and what the webpage covers?

Be inclusive in your assessment - if there's a reasonable chance the webpage contains relevant information, mark it as relevant. Only mark as irrelevant if the webpage topic is clearly unrelated to the search intent.

Guidelines:
- Focus on potential relevance, not perfect matches
- Consider indirect relationships and background information that might be useful
- A webpage doesn't need to fully answer the search intent to be relevant
- Technical, academic, news, or reference content is often valuable for research purposes
- The search intent and the webpage summary must be written in the same language
- Output language must match the language of the original task

Search Intent: {search_intent}

Webpage Summary: {webpage_summary}

Assess whether this webpage is relevant to the search intent. Output your assessment in JSON format:

{{"relevant": true}} if the webpage could contain information valuable for the search intent
{{"relevant": false}} if the webpage is clearly unrelated to the search intent

Your output must be valid JSON format with only the "relevant" field containing a boolean value."""

def get_search_completeness_assessment_prompt(search_intent: str, refined_evidence_list: List[str], used_sub_queries: List[str]) -> str:
    """
    Generate a prompt for assessing whether collected evidence can satisfy a search intent,
    and if not, what additional searches are needed.
    
    Args:
        search_intent (str): The specific information being searched for
        refined_evidence_list (List[str]): List of refined evidence extracted from webpages
        used_sub_queries (List[str]): List of sub queries that have already been used for searching
        
    Returns:
        str: The prompt for search completeness assessment
    """
    evidence_text = "\n\n".join([f"Evidence {i+1}:\n{evidence}" for i, evidence in enumerate(refined_evidence_list)])
    used_queries_text = "\n".join([f"- {query}" for query in used_sub_queries])
    
    return f"""Your task is to assess whether the collected evidence can satisfy a specific search intent, and if not, determine what additional searches are needed.

You will be given:
1. A search intent - what specific information is being sought
2. Multiple pieces of refined evidence - key information extracted from relevant webpages
3. Previously used sub queries - the search queries that have already been executed

Your job is to:
1. Analyze whether the collected evidence adequately addresses the search intent
2. Identify if there are key aspects of the search intent that remain unaddressed
3. If the evidence is insufficient, specify what additional information is needed
4. Generate new sub queries that are different from the previously used ones

Assessment criteria:
- Does the collected evidence directly address the main aspects of the search intent?
- Are there important details, perspectives, or components of the search intent missing?
- Is the evidence comprehensive enough to provide a complete answer to the search intent?
- What specific information gaps exist that would require additional searches?

Search Intent: {search_intent}

Previously Used Sub Queries:
{used_queries_text}

Collected Evidence:
{evidence_text}

Based on the search intent and the collected evidence, assess whether the information is sufficient to adequately address the search intent. If additional searches are needed, specify what information is missing and generate new sub queries that are different from the previously used ones.

Guidelines for additional searches:
- Focus on information gaps that are clearly not covered by the existing evidence
- Be specific about what information is missing
- Consider different perspectives, recent developments, or specialized aspects not covered
- Generate sub queries that are distinct from the previously used ones
- Use different keywords, angles, or approaches compared to the used sub queries
- Limit to 3-5 most important additional searches if needed
- Output language must match the language of the original task

Output your assessment in JSON format:

{{"satisfactory": true, "sub_queries": []}} if the collected evidence adequately addresses the search intent

{{"satisfactory": false, "sub_queries": ["specific search query 1", "specific search query 2", ...]}} if additional searches are needed to fill information gaps

Your output must be valid JSON format with:
- "satisfactory": boolean indicating if the collected evidence satisfies the search intent
- "sub_queries": array of specific search queries needed to fill information gaps (empty if satisfactory is true), ensuring these are different from the previously used sub queries"""

def get_task_integration_prompt(task: str, search_intents: list, evidences: list, initial_answer: str = None) -> str:
    """
    Generate a prompt for integrating task information with search intents and corresponding evidence
    to produce a concise and direct response. This prompt will be used by another agent to answer the task.
    
    Args:
        task (str): The original task or question to be solved
        search_intents (list): List of search intents used to gather information
        evidences (list): List of evidence corresponding to each search intent
        initial_answer (str): An initial answer that may not be accurate (optional)
        
    Returns:
        str: The prompt for another agent to generate the final answer
    """
    # Filter out empty or None evidences and their corresponding intents
    filtered_pairs = []
    for intent, evidence in zip(search_intents, evidences):
        if evidence and evidence.strip() and evidence != "No helpful information found":
            filtered_pairs.append((intent, evidence))
    
    # Organize search intents and evidence pairs
    if filtered_pairs:
        intent_evidence_text = []
        for i, (intent, evidence) in enumerate(filtered_pairs, 1):
            intent_evidence_text.append(f"""Information Source {i}:
Search Intent: {intent}
Evidence: {evidence}""")
        
        organized_info = "\n\n".join(intent_evidence_text)
        info_section = f"""
Available Information:
{organized_info}
"""
    else:
        info_section = "\nNo relevant evidence was found from external searches.\n"
    
    initial_answer_section = f"""
Reference Answer (may contain inaccuracies - use critically):
{initial_answer}
""" if initial_answer and initial_answer.strip() else ""
    
    return f"""You are tasked with providing a direct, concise answer to the following question based on the available information.

Question:
{task}
{info_section}{initial_answer_section}
Instructions:
- Provide a direct, concise answer to the question
- Use the evidence provided to support your answer
- If there is a reference answer, cross-check it against the evidence for accuracy
- Do not include explanations, reasoning steps, or background information in the final answer
- If the available information is insufficient to answer the question definitively, try your best to answer the question
- Focus only on answering what is specifically asked
- Output language must match the language of the original Question

Your response should be the direct answer only."""


def get_information_organization_prompt(task, search_intents, valid_web_pages_list):
    """
    Generate a prompt to organize search intents and collected information into logical steps.
    
    Args:
        task (str): The original task/question
        search_intents (list): List of search intents used to gather information
        valid_web_pages_list (list): List of lists containing valid web pages for each search intent
        
    Returns:
        str: The prompt for organizing information into logical steps
    """
    # Organize search intents and corresponding web information
    intent_info_sections = []
    
    for i, (intent, web_pages) in enumerate(zip(search_intents, valid_web_pages_list), 1):
        # Format web page information
        web_info_list = []
        for j, page in enumerate(web_pages, 1):
            url = page.get("url", "Unknown URL")
            refined_info = page.get("refined_info", "")
            if refined_info and refined_info.strip() and refined_info != "No helpful information found":
                web_info_list.append(f"""-- Web {j}: {url}
Info: {refined_info}""")
        
        if web_info_list:
            web_info_text = "\n\n".join(web_info_list)
            intent_info_sections.append(f"""- Search Intent {i}: {intent}
Extracted Info:
{web_info_text}""")
    
    if intent_info_sections:
        organized_info = "\n\n".join(intent_info_sections)
    else:
        organized_info = "No search intents or extracted information available."
    
    return f"""You are tasked with organizing search intents and collected information into logical steps for solving a task.
Task: {task}

Information Collected:
{organized_info}

Your task is to:
1. Analyze the search intents and merge any duplicate or similar ones
2. Organize them into logical steps that would solve the given task
3. Summarize the relevant information for each step

Please output in the following format:

<logic>
The task requires the following steps and information:

Step 1: [Description of the logical step]
Info: [Summarized relevant information from web sources]

Step 2: [Description of the logical step]
Info: [Summarized relevant information from web sources]

...
</logic>

Guidelines:
- Merge similar or duplicate search intents into single logical steps
- Focus on information that is directly relevant to solving the task
- Present steps in a logical order that would lead to solving the task
- Keep information summaries concise but comprehensive
- Only organize the available information and methodology needed to solve the task
- Output language must match the language of the original task
- Wrap your entire organized output in <logic> </logic> blocks"""

def get_combined_reasoning_prompt(task, search_intents, web_pages, search_summary=None, organized_information=None):
    """
    Combined prompt that takes search intents and web pages, then requires the agent to generate a final answer.
    This combines the functionality of information organization and final reasoning into a single step.
    """
    # Format the web pages information
    web_pages_info = ""
    for i, intent in enumerate(search_intents):
        web_pages_info += f"\n=== Search Intent {i+1}: {intent} ===\n"
        if i < len(web_pages) and web_pages[i]:
            for j, page in enumerate(web_pages[i]):
                web_pages_info += f"\nSource {j+1} (URL: {page.get('url', 'N/A')}):\n"
                web_pages_info += f"{page.get('refined_info', page.get('content', 'No content available'))}\n"
        else:
            web_pages_info += "No relevant information found for this search intent.\n"
        if search_summary is not None:
            web_pages_info += f"\n Search Summary for Search Intent {i+1}: {search_summary[i]}\n"
    if organized_information is not None:
        web_pages_info += f"\n=== Potential Solution Analysis ===\nBelow is a potential solving approach that has been derived from the above information sources. This solution framework may contain gaps or inaccuracies and should be critically evaluated against the detailed source information provided above. Use this as a reference guide while incorporating the specific details and evidence from the authoritative sources to validate, refine, or correct the proposed methodology:\n\n{organized_information}\n"

    return f"""You are a world-class expert in reasoning and information analysis. You have been presented with a complex problem that requires careful analysis of collected information and strategic reasoning to reach the correct conclusion.

Scenario: You are working on a challenging problem where research has been conducted through multiple search intents, gathering information from various web sources. This information may contain inaccuracies, contradictions, or gaps. Your expertise lies in:
- Critically evaluating information quality and relevance
- Identifying and filtering out incorrect or misleading data
- Synthesizing reliable information from multiple sources
- Assessing source authority and credibility based on URLs and domains
- Filling knowledge gaps using your extensive expertise
- Drawing logical conclusions from incomplete or noisy data

Task: {task}

Collected Information from Research:
{web_pages_info}

Your mission as an expert analyst:
1. **Source Authority Assessment**: Evaluate the credibility and authority of each source based on its URL and domain. Consider factors such as:
   - Government websites (.gov, official government domains)
   - Academic institutions (.edu, university websites)
   - Reputable news organizations and established media outlets
   - Official organization websites
   - Peer-reviewed journals and scholarly publications
   - Well-known encyclopedias and reference sources

2. **Critical Analysis**: Examine each piece of information with a skeptical eye. Question the reliability, relevance, and accuracy of the provided data from different sources.

3. **Information Filtering**: Identify and discard any information that is:
   - Outdated or no longer accurate
   - Contradictory to reliable sources
   - Irrelevant to the specific task
   - Unsubstantiated or speculative
   - Duplicated across sources

4. **Conflict Resolution**: When information conflicts between sources:
   - **Prioritize authoritative sources** over less credible ones
   - Give precedence to government, academic, and established institutional sources
   - Cross-reference with multiple authoritative sources when possible
   - Clearly identify when information comes from less reliable sources

5. **Cross-Source Validation**: Compare information across different sources to identify consistent facts and flag contradictions, always weighing source authority in your assessment.

6. **Gap Identification**: Recognize where critical information is missing and leverage your knowledge base to fill these gaps where possible.

7. **Synthesis and Reasoning**: Combine the validated information with your expertise to reason through the problem systematically. Organize the relevant facts and methodology needed to solve the task, giving appropriate weight to source authority.

8. **Answer Generation**: Based on your analysis and synthesis, generate the most accurate answer to the task, prioritizing information from the most authoritative sources.

Requirements for your final answer:
- Provide ONLY the direct, specific answer to the question
- Be concise and precise (like "37.4 million" for a population question)
- No explanations, reasoning steps, or additional commentary
- If multiple pieces of information are required, present them clearly and briefly
- Ensure the answer directly addresses what was asked
- Base your answer primarily on reliable, authoritative sources
- When conflicts exist, trust more authoritative sources over less credible ones
- Wrap your final answer in <answer> </answer> tags
- Output language must match the language of the original task

<answer>
[Your final answer here]
</answer>"""

