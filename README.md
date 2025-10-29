# Codes for MDP-Agent

### Evaluation

Before running the evaluation, you need to start the VLLM server for the reasoning and auxiliary models. And check the infrastructure section to start the search and web scraping service.

Evaluation case:
```bash
python src/run_evaluation.py \
    --reasoning_model QwQ-32B \
    --reasoning_model_api_key empty \
    --reasoning_model_base_url http://localhost:25678/v1/ \
    --auxiliary_model Qwen2.5-7B \
    --auxiliary_model_api_key empty \
    --auxiliary_model_base_url http://localhost:25679/v1/ \
    --max_retries 3 \
    --search_topk 20 \
    --max_actions 10 \
    --max_diffuse_times 5 \
    --search_index webpage \
    --use_cache_search \
    --eval_task WebWalker \
    --version QwQ-32B \
    --use_llm_equivalence  

```


The Qwen models are hosted using VLLM:
```bash
vllm serve qwen2.5-7b-instruct --port 25678
vllm serve QwQ-32B --port 25679
```


### Infrastructure

Efficient infrastructure is crucial for deep search applications, as it helps save resources and improve overall performance. Here, we provide a service that combines Google Search and Jina for web page retrieval. This service exposes an HTTP API that accepts two parameters: `query` and `topk`. It first uses the Google Search API to obtain search results, then leverages the Jina Reader API to fetch the content of the resulting web pages.

To optimize resource usage, we deploy a MySQL service to cache both search results and web page contents. This ensures that repeated queries are served quickly without redundant external requests.

### Setup Instructions

1. **Deploy MySQL with Docker**

   If this is your first time using the service, pull the MySQL Docker image:

   ```bash
   docker pull mysql:8.0
   ```

2. **Start MySQL Container with Custom User, Password, and Port**

   Run the MySQL container with your own username, password, and port (e.g., 3306):

   ```bash
   docker run -d \
     --name GoAgent-mysql \
     -e MYSQL_ROOT_PASSWORD=your_password \
     -e MYSQL_USER=your_user \
     -e MYSQL_PASSWORD=your_password \
     -e MYSQL_DATABASE=search \
     -p 3306:3306 \
     mysql:8.0
   ```

   > Replace `your_user` and `your_password` with your desired username and password. You can also change `-p 3306:3306` to use a different port if needed.

   After starting, the MySQL service will be available on your local machine at port 3306.

   Check the script at `tools/db/build_db.py` and use the `build_db(db_name)` function to create the necessary database structure.

3. **Configure API Keys**

   Update the configuration file at `data/api_dict.json` with your Google Search API key, CSE ID, and Jina API key. Example:

   ```json
   {
       "db": {
           "root": {
               "host": "localhost",
               "port": 3306,
               "user": "your_user",
               "password": "your_password"
           }
       },
       "jina": {
           "api_key": "your_jina_api_key"
       },
       "search_engine": {
           "google": {
               "api_key": "your_google_api_key",
               "cse_id": "your_cse_id"
           }
       }
   }
   ```

4. **Run the Search Service**

   Start the search and web scraping service locally:

   ```bash
   python -m tools.db.search_app
   ```

   You can configure the port and other settings in the `tools/db/search_app.py` file. If needed, you can also replace this service with your own custom search backend.

This setup provides a robust, resource-efficient search infrastructure for deep search tasks, combining fast retrieval with persistent caching.

A case:

```bash
curl localhost:12347/search_v1?query=google&topk=5
```

You will get the following response:

```json
{
  "query": "google",
  "total_results": 5,
  "results": [
    {
      "id": 1,
      "title": "Google",
      "url": "https://www.google.com/",
      "site_name": "www.google.com",
      "date": "",
      "snippet": "Search the world's information, including webpages, images, videos and more. Google has many special features to help you find exactly what you're looking ...",
      "context": "..."
    },
  ]
}
```

Along with the web search service, we highly recommend organizing your search cache in a local data warehouse. In this project, we store cached web pages in Elasticsearch (ES). As your ES cache grows, you can perform searches not only via web search but also directly over your local cache, which can significantly improve both efficiency and search quality.

### Setting Up Elasticsearch

1. **Download and Start Elasticsearch**

   Download Elasticsearch from the [official website](https://www.elastic.co/downloads/elasticsearch). After extracting, start the ES service:

   ```bash
   ./bin/elasticsearch
   ```
2. **generate gist memory for each web page**

   Check the script at `tools/index/memorize.py`. It generates gist memory for each web page.

2. **Build and Populate the ES Index**

   Check the script at `tools/index/index_web.py`. On first use, you should run the `create_index()` function to initialize the index. Afterwards, you can index cached web pages into ES as they are collected.

3. **Hybrid Search with Embeddings**

   We use hybrid search in this project, combining traditional keyword search with dense retrieval using embeddings. For embedding, we use the `bge-m3` model. You need to start a vLLM server with this model:

   ```bash
   vllm serve ... --port 25883
   ```

   (Replace `...` with the appropriate model path and options.)

4. **Start the Local ES Search Service**

   Launch the cache-based search service:

   ```bash
   python -m tools.retrieval.search_app
   ```

   This will provide a search API powered by your local Elasticsearch instance, leveraging both keyword and embedding-based retrieval for improved results.

By combining web search with a robust local cache in Elasticsearch and hybrid search techniques, you can achieve faster and more accurate search results for deep search tasks.

A case:

```bash
curl localhost:39118/batch_search -X POST -H "Content-Type: application/json" -d '{"queries": ["nature", "science"], "topk": 5}'
```

You will get the following response:

```json
{
  "results": [
    {
      "content": "Published Time: Wed, 04 Jun 2025 12:01:25 GMT\n\n# WRITING NATURE",
      "score": 1.5914185,
      "snippet": "the poem you wanted, so I hope you will forgive me for sending it to ... ThE PoET's PAEAN To ThE WATER cyclE, TURNEd To. A PhoToGRAPhER's cElEBRATIoN ...",
      "title": "WRITING NATURE",
      "url": "https://aba.org.uk/assets/catalogues/215_DPS.pdf"
    }
  ],
}
```