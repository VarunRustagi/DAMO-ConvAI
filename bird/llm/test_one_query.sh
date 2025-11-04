#!/bin/bash
# Test SmolLM3 with just ONE query to verify it works

cd /Users/shtlpmac084/SLMs/DAMO-ConvAI/bird/llm
source venv/bin/activate

echo "============================================"
echo "Testing SmolLM3 with 1 query only"
echo "============================================"

python3 -u ./src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./exp_result/test_output/ \
    --use_knowledge False \
    --mode dev \
    --device cpu \
    --max_new_tokens 256 \
    --temperature 0.0 \
    --num_sample_rows 2 \
    --debug  # This limits to 3 examples

echo ""
echo "============================================"
echo "Test complete! Check: exp_result/test_output/predict_dev.json"
echo "============================================"

