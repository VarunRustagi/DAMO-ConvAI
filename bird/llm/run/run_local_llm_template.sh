#!/bin/bash
# Generic template for running any HuggingFace LLM on BIRD benchmark
# Copy this file and modify the model_name to test different models

# ============================================================================
# Configuration - MODIFY THESE
# ============================================================================
eval_path='./data/dev.json'
db_root_path='./data/dev_databases/'
mode='dev'

# MODEL CONFIGURATION - Change this for different models
model_name='HuggingFaceTB/SmolLM3-3B'  # Examples:
# model_name='meta-llama/Llama-3.2-3B-Instruct'
# model_name='mistralai/Mistral-7B-Instruct-v0.3'
# model_name='google/gemma-2-2b-it'
# model_name='Qwen/Qwen2.5-7B-Instruct'

# Extract model nickname for output folder (e.g., "smollm3", "llama3")
model_nickname=$(basename ${model_name} | tr '[:upper:]' '[:lower:]' | sed 's/[-_].*//g' | head -c 10)

device='cuda'
load_in_8bit=false  # Set to true for large models (7B+)

# Generation parameters
max_new_tokens=512
temperature=0.0
num_sample_rows=3
use_chat_template='--use_chat_template'  # Remove if model doesn't support chat

# Output paths (automatically named based on model)
data_output_path="./exp_result/${model_nickname}_output/"
data_kg_output_path="./exp_result/${model_nickname}_output_kg/"

debug=false

# ============================================================================
# Run Predictions
# ============================================================================

echo "=========================================="
echo "Running Local LLM on BIRD Benchmark"
echo "Model: ${model_name}"
echo "Nickname: ${model_nickname}"
echo "Device: ${device}"
echo "=========================================="

# Build arguments
common_args="--eval_path ${eval_path} \
--db_root_path ${db_root_path} \
--model_name ${model_name} \
--device ${device} \
--mode ${mode} \
--max_new_tokens ${max_new_tokens} \
--temperature ${temperature} \
--num_sample_rows ${num_sample_rows} \
${use_chat_template}"

if [ "$load_in_8bit" = true ]; then
    common_args="${common_args} --load_in_8bit"
fi

if [ "$debug" = true ]; then
    common_args="${common_args} --debug"
fi

# Run WITH knowledge
echo ""
echo "==> Generating predictions WITH external knowledge..."
python3 -u ./src/local_llm_request.py \
    ${common_args} \
    --data_output_path ${data_kg_output_path} \
    --use_knowledge True

# Run WITHOUT knowledge
echo ""
echo "==> Generating predictions WITHOUT external knowledge..."
python3 -u ./src/local_llm_request.py \
    ${common_args} \
    --data_output_path ${data_output_path} \
    --use_knowledge False

echo ""
echo "=========================================="
echo "✅ Prediction generation complete!"
echo "=========================================="

