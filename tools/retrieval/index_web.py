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

def create_index(index_name="webpage"):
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

def truncate_text(text, max_length=4096):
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
                    
            texts = [truncate_text(item["summary"], 4096) for item in valid_data]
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
            failed_batch_file = f"data/corpus/web/failed_batch_{i//batch_size + 1}.jsonl"
            os.makedirs(os.path.dirname(failed_batch_file), exist_ok=True)
            save_jsonl(batch, failed_batch_file)
            print(f"Saved failed batch to {failed_batch_file}")

async def process_web_data():
    """Process web data and index into Elasticsearch"""
    
    # Read web summary file
    web_summary_file = "data/corpus/web/web_summary.jsonl"
    
    if not os.path.exists(web_summary_file):
        print(f"Web summary file not found: {web_summary_file}")
        return
    
    print(f"Loading web summaries from {web_summary_file}")
    web_data = load_jsonl(web_summary_file)
    
    print(f"Loaded {len(web_data)} web documents")
    
    # Process data in batches for indexing
    batch_size = 10000
    total_processed = 0
    
    for i in range(0, len(web_data), batch_size):
        batch = web_data[i:i+batch_size]
        
        # Prepare documents for indexing
        accumulated_data = []
        for item in batch:
            doc = {
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "content": item.get("text", ""),
                "summary": item.get("summary", "")
            }
            accumulated_data.append(doc)
        
        print(f"Indexing batch of {len(accumulated_data)} documents")
        await index_documents(accumulated_data, "webpage")
        total_processed += len(accumulated_data)
        print(f"Total processed so far: {total_processed}")
    
    print(f"Finished processing. Total documents indexed: {total_processed}")



if __name__ == "__main__":
    create_index()
    asyncio.run(process_web_data())
