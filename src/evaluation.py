from utils import *
from collections import defaultdict
import re
import string
from openai import OpenAI
import os
from config import Configuration
from agent import get_judge_agent

def normalize_answer_qa(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.strip().split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def evaluate_llm_equivalence(data):
    """Evaluate LLM equivalence for items that don't have it yet"""
    config = Configuration.from_runnable_config()
    auxiliary_agent = get_judge_agent(config)
    
    # Prepare data for batch LLM equivalence evaluation
    items_to_evaluate = []
    prompts = []
    
    for i, line in enumerate(data):
        if "llm_equivalence" not in line and "predicted_answer" in line:
            prompt = f"""You are an evaluation assistant. Please determine if the predicted answer is equivalent to the labeled answer.

Question: {line["Question"]}

Labeled Answer: {line["answer"]}

Predicted Answer: {line["predicted_answer"]}

Are these answers equivalent? Please respond with "Correct" if they are equivalent, or "Incorrect" if they are not equivalent. Do not include any other text.
"""
            prompts.append(prompt)
            items_to_evaluate.append(i)
    
    # Batch evaluate LLM equivalence if there are items to evaluate
    if prompts:
        print(f"Evaluating LLM equivalence for {len(prompts)} items...")
        responses = batch_completion(
            auxiliary_agent,
            config.auxiliary_model,
            prompts,
            max_tokens=512
        )
        
        # Process responses and update data
        for idx, response_text in enumerate(responses):
            data_idx = items_to_evaluate[idx]
            llm_judge = response_text.lower().strip() == "correct" and \
                not ("incorrect" in response_text.lower() or \
                        "wrong" in response_text.lower() or \
                        "not correct" in response_text.lower())
            data[data_idx]["llm_equivalence"] = llm_judge
            data[data_idx]["llm_response"] = response_text

def calculate_metrics_by_level(data, use_llm_equivalence=True):
    # Initialize metrics dictionary for each level
    # Evaluate LLM equivalence for items that don't have it yet
    if use_llm_equivalence:
        evaluate_llm_equivalence(data)
    level_metrics = defaultdict(lambda: {"correct": 0, "total": 0, "f1_scores": [], "llm_equivalence": []})
    
    def tokenize(text):
        # Simple tokenization by splitting on whitespace and removing punctuation
        return [word.lower().strip('.,!?()[]{}') for word in text.split() if word.strip()]
    
    def calculate_f1(pred_tokens, gold_tokens):
        # Calculate precision and recall
        pred_set = set(pred_tokens)
        gold_set = set(gold_tokens)
        
        if not pred_set or not gold_set:
            return 0.0
            
        precision = len(pred_set & gold_set) / len(pred_set)
        recall = len(pred_set & gold_set) / len(gold_set)
        
        if precision + recall == 0:
            return 0.0
            
        return 2 * (precision * recall) / (precision + recall)
    
    # Calculate metrics for each example
    for line in data:
        if "Level" in line:
            pass
        elif "difficulty_level" in line:
            line["Level"] = line["difficulty_level"]
        elif "problem_topic" in line:
            line["Level"] = line["problem_topic"]
        else:
            pass
        try:
            level = line["Level"]
        except:
            # print(line)
            continue
        level_metrics[level]["total"] += 1
        
        true_answer = normalize_answer_qa(line["answer"])
        if "predicted_answer" not in line:
            print(line)
            continue
        pred_answer = normalize_answer_qa(line["predicted_answer"])
        if true_answer == pred_answer:
            level_metrics[level]["correct"] += 1

        # Calculate F1
        pred_tokens = tokenize(pred_answer)
        gold_tokens = tokenize(true_answer)
        f1_score = calculate_f1(pred_tokens, gold_tokens)
        level_metrics[level]["f1_scores"].append(f1_score)
        if "llm_equivalence" in line:
            level_metrics[level]["llm_equivalence"].append(line["llm_equivalence"])
        else:
            level_metrics[level]["llm_equivalence"].append(False)
    # Print metrics for each level
    print("\nMetrics by Level:")
    print("-" * 50)
    res = defaultdict(dict)
    for level in sorted(level_metrics.keys()):
        total = level_metrics[level]["total"]
        correct = level_metrics[level]["correct"]
        em = correct / total if total > 0 else 0
        avg_f1 = sum(level_metrics[level]["f1_scores"]) / total if total > 0 else 0
        res[level]["em"] = round(em, 4)
        res[level]["avg_f1"] = round(avg_f1, 4)
        res[level]["llm_equivalence_correct"] = round(sum(level_metrics[level]["llm_equivalence"]) / total if total > 0 else 0, 4)
        res[level]["total"] = total
        res[level]["correct"] = correct
        print(f"Level {level}:")
        print(f"Total samples: {total}")
        print(f"Correct predictions: {correct}")
        print(f"Exact Match (EM): {em:.4f}")
        print(f"LLM Equivalence: {round(res[level]['llm_equivalence_correct'], 4)}")
        print(f"F1 Score: {round(avg_f1, 4)}")
        print("-" * 50)
    
    level_keys = list(res.keys())
    n_levels = len(level_keys)
    
    res["average"]["llm_equivalence_correct"] = round(sum([res[level]["llm_equivalence_correct"]*res[level]["total"] for level in level_keys]) / sum([res[level]["total"] for level in level_keys]), 4)
    res["average"]["total"] = sum([res[level]["total"] for level in level_keys])
    res["average"]["correct"] = sum([res[level]["correct"] for level in level_keys])
    res["average"]["em"] = round(res["average"]["correct"] / res["average"]["total"], 4)
    return res




