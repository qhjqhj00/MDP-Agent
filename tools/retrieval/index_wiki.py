from elasticsearch import Elasticsearch
import requests
import json
import asyncio
from my_own_tools import *
import os

tokenizer = get_tokenizer()
es = Elasticsearch("http://localhost:9200")

import aiohttp
from openai import AsyncOpenAI


async def get_embedding_from_vllm(texts):
    """Get embeddings from vllm service running on localhost:8000 for a batch of texts"""
    if isinstance(texts, str):
        texts = [texts]
    client = AsyncOpenAI(
        api_key="not-needed",
        base_url="http://localhost:25678/v1/"
    )
    
    response = await client.embeddings.create(
            input=texts,
            model="bge-m3" # The model name will be det ermined by what's running on vLLM
        )
    return [data.embedding for data in response.data]

def create_index(index_name="wikipedia"):
    """Create Elasticsearch index with mappings
    
    Args:
        index_name: Name of the ES index to create
    """
    # Create index with mappings
    mapping = {
        "mappings": {
            "properties": {
                "url": {"type": "keyword"},
                "title": {"type": "text"}, 
                "summary": {"type": "text"},
                "content": {"type": "text"},
                "content_embedding": {"type": "dense_vector", "dims": 1024}
            }
        }
    }

    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    es.indices.create(index=index_name, body=mapping)

def truncate_text(text, max_length=1024):
    """Truncate text to max_length"""
    return tokenizer.decode(tokenizer.encode(text)[:max_length])

async def index_documents(data, index_name="webpage"):
    """Index documents into Elasticsearch with embeddings
    
    Args:
        data: List of dicts with keys: url, snippet, title, content
        index_name: Name of the ES index to index into
    """
    # Process in batches of 100 documents
    batch_size = 500
    for i in range(0, len(data), batch_size):
        print(f"Processing batch {i//batch_size + 1} of {len(data)//batch_size}")
        batch = data[i:i+batch_size]
        
        try:
            # Get embeddings for current batch
            valid_data = []
            embedding_tasks = []
            for item in batch:
                try:
                    valid_data.append(item)
                except Exception as e:
                    print(f"Error processing item: {e}")
                    continue
                    
            texts = [truncate_text(item["summary"], 2048) for item in valid_data]
            # print(texts)
            embeddings = await get_embedding_from_vllm(texts)

            # Build bulk data for current batch
            bulk_data = []
            for doc, embedding in zip(valid_data, embeddings):
                doc["content_embedding"] = embedding
                bulk_data.append({"index": {"_index": index_name}})
                bulk_data.append(doc)
            
            # Bulk index current batch
            es.bulk(body=bulk_data)
            es.indices.refresh(index=index_name)
        except Exception as e:
            print(f"Error processing batch {i//batch_size + 1}: {e}")
            # Save failed batch to file
            failed_batch_file = f"data/corpus/wiki/failed_batch_{i//batch_size + 1}.jsonl"
            os.makedirs(os.path.dirname(failed_batch_file), exist_ok=True)
            save_jsonl(batch, failed_batch_file)
            print(f"Saved failed batch to {failed_batch_file}")

async def process_wiki_data():
    """Process wiki data and index into Elasticsearch"""
    
    # Read summary files to build url to summary dict
    url_to_summary = {}
    
    summary_files = [
        "data/corpus/wiki/wiki_summary_0.jsonl",
        "data/corpus/wiki/wiki_summary_1.jsonl"
    ]
    
    for summary_file in summary_files:
        if os.path.exists(summary_file):
            print(f"Loading summaries from {summary_file}")
            summary_data = load_jsonl(summary_file)
            for item in summary_data:
                url_to_summary[item["url"]] = item["summary"]
    
    print(f"Loaded {len(url_to_summary)} summaries")
    
    # Traverse wiki_json directory
    wiki_json_path = "wiki_json"
    accumulated_data = []
    total_processed = 0
    
    for root, dirs, files in os.walk(wiki_json_path):
        for file in files:
            if file.startswith("wiki_"):
                file_path = os.path.join(root, file)
                print(f"Processing {file_path}")
                
                file_data = load_jsonl(file_path)
                
                for line in file_data:
                    url = line.get("url")
                    content = line.get("text", "")
                    
                    if content and url in url_to_summary:
                        # Create document for indexing
                        doc = {
                            "url": url,
                            "title": line.get("title", ""),
                            "content": content,
                            "summary": url_to_summary[url]
                        }
                        accumulated_data.append(doc)
                        
                        # Index when we have 10000 documents
                        if len(accumulated_data) >= 10000:
                            print(f"Indexing batch of {len(accumulated_data)} documents")
                            await index_documents(accumulated_data, "wikipedia")
                            total_processed += len(accumulated_data)
                            print(f"Total processed so far: {total_processed}")
                            accumulated_data = []
    
    # Index remaining documents
    if accumulated_data:
        print(f"Indexing final batch of {len(accumulated_data)} documents")
        await index_documents(accumulated_data, "wikipedia")
        total_processed += len(accumulated_data)
    
    print(f"Finished processing. Total documents indexed: {total_processed}")


if __name__ == "__main__":
    create_index()

    asyncio.run(process_wiki_data())
