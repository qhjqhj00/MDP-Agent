from graph import get_graph
from langchain_core.messages import HumanMessage
from config import Configuration
from datetime import datetime
from evaluation import calculate_metrics_by_level
from collections import defaultdict
from utils import *
from tqdm import tqdm
import os

config = Configuration.from_runnable_config()
graph = get_graph(config)

task = config.eval_task
if task == "GAIA":
    data = load_json("data/GAIA/dev.json") 
elif task == "WebWalker":
    data = load_json("data/WebWalker/test.json")
else:
    raise ValueError(f"Invalid task: {task}")

if not os.path.exists(f"data/{task}/results"):
    os.makedirs(f"data/{task}/results")

save_file = f"data/{task}/results/{config.version}.{datetime.now().strftime('%Y-%m-%d_%H:%M')}.jsonl"
with open(save_file, "w") as f:
    json.dump(config.__dict__, f, ensure_ascii=False)
    f.write("\n")

for line in tqdm(data):
    question = line["Question"]
    answer = line["answer"]

    for attempt in range(config.max_retries):
        try:
            result = graph.invoke({"messages": [{"role": "user", "content": question}], "true_answer": answer, "token_stats": {"data_processing": {"input": 0, "output": 0}, "reasoning": {"input": 0, "output": 0}}},{"recursion_limit": 50})
            line["predicted_answer"] = result["predicted_answer"]
            line["search_intent"] = result["search_intent"]
            line["sub_queries"] = result["sub_queries"]
            line["valid_web_pages"] = result["valid_web_pages"]
            line["search_summary"] = result["search_summary"]
            line["organized_info"] = result["organized_info"]
            line["token_stats"] = result["token_stats"]
            line["statistic"] = {"num_web_retrieved": result["num_web_retrieved"], "num_web_browsed": result["num_web_browsed"], "num_sub_queries": result["num_sub_queries"]}
            line["status"] = "success"
            line["attempts"] = attempt + 1            
            break
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {str(e)}")
            if attempt == config.max_retries - 1:
                line["status"] = "error"
                line["search_intent"] = []
                line["sub_queries"] = []
                line["valid_web_pages"] = []
                line["search_summary"] = []
                line["organized_info"] = []
                line["error"] = str(e)
                line["attempts"] = config.max_retries
            else:
                continue
    if "predicted_answer" not in line:
        line["predicted_answer"] = ""
    if config.eval_task == "WebWalker":
        line["Level"] = line["difficulty_level"]
    with open(save_file, "a") as f:
        json.dump(line, f, ensure_ascii=False)
        f.write("\n")
    print("="*100)

level_metrics = calculate_metrics_by_level(data, use_llm_equivalence=config.use_llm_equivalence)
level_metrics["save_file"] = save_file
with open(f"data/{task}/metrics.jsonl", "a") as f:
    f.write(json.dumps(level_metrics, ensure_ascii=False))
    f.write("\n")




