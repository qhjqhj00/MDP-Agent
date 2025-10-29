from src.utils import *
from src.config import Configuration
from src.agent import *
from src.prompt import *
import os
import json
from tqdm import tqdm
import concurrent.futures

config = Configuration()
config = config.from_runnable_config()

print(config)
auxiliary_agent = get_auxiliary_agent(config)

save_file = "data/corpus/web/web_summary.jsonl"
json_path = "data/corpus/web/webpage.jsonl"

if os.path.exists(save_file):
    data = load_jsonl(save_file)
    processed_url = [line["url"] for line in data]
else:
    processed_url = []
print(json_path)
tmp_data = load_jsonl(json_path)

tokenizer = get_tokenizer()
def truncate_text(text, max_length=1024):
    """Truncate text to max_length"""
    return tokenizer.decode(tokenizer.encode(text)[:max_length])

def process_line(line):
    try:
        content = line["content"]
        # content = clean_webpage_content(content)
        content = truncate_text(content, 10000)

        prompt = get_summarize_webpage_prompt(content)
        prompt = qwen_no_think_template.format(prompt=prompt)
        response = stream_completion(auxiliary_agent, config.auxiliary_model, prompt, stream=False)
        return {"url": line["url"], "text": content, "title": line["title"], "summary": response}
    except Exception as e:
        print(e)
        return None

with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
    futures = []
    for line in tmp_data:
        content = clean_webpage_content(line["content"])
        if len(content) < 10:
            continue
        line["content"] = content
        if line["url"] in processed_url:
            continue 
        processed_url.append(line["url"])
        futures.append(executor.submit(process_line, line))
    
    print(f"Processing {len(futures)} tasks...")
    for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing"):
        result = future.result()
        if result is not None:
            save_line(result, save_file)









