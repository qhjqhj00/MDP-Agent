 #!/bin/bash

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
