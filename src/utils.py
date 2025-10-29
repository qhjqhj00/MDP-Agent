import json
import re
import time
import concurrent.futures
from pydantic import BaseModel

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    BLACK = '\033[30m'
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    BG_BLACK = '\033[40m'
    BG_RED = '\033[41m'
    BG_GREEN = '\033[42m'
    BG_YELLOW = '\033[43m'
    BG_BLUE = '\033[44m'
    BG_MAGENTA = '\033[45m'
    BG_CYAN = '\033[46m'
    BG_WHITE = '\033[47m'

def print_color(text, color):
    print(f"{color}{text}{bcolors.ENDC}")

def load_jsonl(file_path):
    with open(file_path, 'r') as file:
        return [json.loads(line) for line in file]

def save_jsonl(data, file_path):
    with open(file_path, 'w') as file:
        for item in data:
            file.write(json.dumps(item, ensure_ascii=False) + '\n')

def save_line(line, file_path):
    with open(file_path, 'a') as file:
        file.write(json.dumps(line, ensure_ascii=False) + '\n')

def load_json(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)

def save_json(data, file_path):
    with open(file_path, 'w') as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

def clean_webpage_content(content: str) -> str:
    if not content:
        return ""
    
    # Remove URLs (http/https/ftp/www patterns)
    url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+|ftp://[^\s<>"{}|\\^`\[\]]+|www\.[^\s<>"{}|\\^`\[\]]+'
    content = re.sub(url_pattern, '', content)
    
    # Remove email addresses
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    content = re.sub(email_pattern, '', content)
    
    # Replace consecutive placeholder characters with single ones
    # Common placeholders: dots, dashes, underscores, asterisks, equals, newlines
    placeholder_patterns = [
        (r'\.{2,}', '.'),  # Multiple dots to single dot
        (r'-{2,}', '-'),   # Multiple dashes to single dash
        (r'_{2,}', '_'),   # Multiple underscores to single underscore
        (r'\*{2,}', '*'),  # Multiple asterisks to single asterisk
        (r'={2,}', '='),   # Multiple equals to single equal
        (r'\n{2,}', '\n'), # Multiple newlines to single newline
        (r'\s{2,}', ' '),  # Multiple spaces to single space
    ]
    
    for pattern, replacement in placeholder_patterns:
        content = re.sub(pattern, replacement, content)
    
    cleaned_content = content.strip()
    
    return cleaned_content

def stream_completion(agent, model_name, prompt, stop=None, note=None, stream=True, schema: BaseModel = None, max_tokens: int = 20000, top_p: float = 0.8, temperature: float = 0.8, repetition_penalty: float = 1.05, min_p: float = 0.05, top_k: int = 20):
    
    num_try = 0
    while num_try < 5:
        try:
            response = agent.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                top_p=top_p,
                temperature=temperature,
                stream=stream,
                stop=stop,
                extra_body={
                    "min_p": min_p,
                    "repetition_penalty": repetition_penalty,
                    'include_stop_str_in_output': True,
                    'top_k': top_k,
                    "guided_json": schema.model_json_schema() if schema else None,
                }
            )
            break
        except Exception as e:
            print(f"Error: {e}")
            num_try += 1
            time.sleep(1)

    if note:
        print_color(note, bcolors.OKGREEN)
    if stream:
        response_content = ""   
        for chunk in response:
            response_content += chunk.choices[0].delta.content
            print(chunk.choices[0].delta.content, end="", flush=True)
        return response_content
    else:
        return response.choices[0].message.content

def batch_completion(agent, model_name, prompts: list, max_tokens: int = 10000, top_p: float = 0.8, temperature: float = 0.8, repetition_penalty: float = 1.05, min_p: float = 0.05, top_k: int = 20, schema: BaseModel = None) -> list:
    """Process multiple prompts in parallel using ThreadPoolExecutor"""
    # print(f"Processing {len(prompts)} prompts in parallel...")
    results = [None] * len(prompts)  # Initialize a list with the same length as prompts
    
    # Define a worker function for threading
    def worker(index, prompt):
        result = stream_completion(
            agent=agent,
            model_name=model_name,
            prompt=prompt,
            max_tokens=max_tokens,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_p=min_p,
            top_k=top_k,
            schema=schema,
            stream=False  # Disable streaming for batch processing
        )
        results[index] = result
    
    # Use ThreadPoolExecutor for concurrent requests
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Map each prompt to the worker function
        futures = {executor.submit(worker, idx, prompt): idx for idx, prompt in enumerate(prompts)}
        
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()  # Get task result, exceptions will be caught if thrown
            except Exception as exc:
                print(f'Generated an exception: {exc}')
                idx = futures[future]
                results[idx] = None
    
    return results


def extract_between(text, start_marker, end_marker):
    """Extracts text between two markers in a string."""
    pattern = re.escape(end_marker [::-1]) + r"(.*?)" + re.escape(start_marker[::-1])
    matches = re.findall(pattern, text[::-1], flags=re.DOTALL)
    if matches:
        return matches[0][::-1].strip()
    return None

def merge_search_results(cache_search_results: list, web_search_results: list, max_characters: int = 100000) -> str:
    merged_web_pages = {}
    for sub_query_result in cache_search_results:
        for web_page in sub_query_result["results"]:
            url = web_page["url"]
            summary = web_page["summary"]
            content = web_page["content"]
            if url not in merged_web_pages and url not in web_search_results:
                merged_web_pages[url] = {
                    "summary": summary,
                    "content": content[:max_characters]
                }
            elif url in web_search_results:
                merged_web_pages[url] = {
                    "summary": web_search_results[url]["content"][:4096],
                    "content": web_search_results[url]["content"][:max_characters]
                }
            else:
                continue
    return merged_web_pages

if __name__ == "__main__":
    # Demo: print all colors in bcolors
    print("Demo of bcolors:")
    for attr in dir(bcolors):
        if attr.isupper():
            color_code = getattr(bcolors, attr)
            print(f"{color_code}{attr}: This is a demo of {attr}{bcolors.ENDC}")

