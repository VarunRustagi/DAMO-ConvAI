#!/bin/bash
# Run SmolLM3-3B on BIRD benchmark

# ============================================================================
# Configuration
# ============================================================================
eval_path='./data/dev.json'
db_root_path='./data/dev_databases/'
mode='dev'  # 'dev' or 'test'

# Model configuration
model_name='HuggingFaceTB/SmolLM3-3B'
device='cpu'  # 'cuda' or 'cpu' - Using CPU since no GPU available
load_in_8bit=false  # Set to true if you want to save GPU memory

# Generation parameters
max_new_tokens=256  # Reduced from 512 to speed up
temperature=0.0  # 0 = greedy decoding (deterministic)
num_sample_rows=1  # Reduced from 3 to speed up (smaller prompts)
use_chat_template='--use_chat_template'  # SmolLM3 supports chat template

# Output paths
data_output_path='./exp_result/smollm_output/'
data_kg_output_path='./exp_result/smollm_output_kg/'

# Optional: Debug mode (test on 3 examples)
debug=true  # ENABLED for quick CPU testing

# ============================================================================
# Run Predictions
# ============================================================================

# Build common arguments
common_args="--eval_path ${eval_path} \
--db_root_path ${db_root_path} \
--model_name ${model_name} \
--device ${device} \
--mode ${mode} \
--max_new_tokens ${max_new_tokens} \
--temperature ${temperature} \
--num_sample_rows ${num_sample_rows} \
${use_chat_template}"

# Add 8-bit loading if enabled
if [ "$load_in_8bit" = true ]; then
    common_args="${common_args} --load_in_8bit"
fi

# Add debug flag if enabled
if [ "$debug" = true ]; then
    common_args="${common_args} --debug"
fi

echo "=========================================="
echo "Running SmolLM3 on BIRD Benchmark"
echo "Model: ${model_name}"
echo "Device: ${device}"
echo "Mode: ${mode}"
echo "=========================================="

# Run WITH knowledge
echo ""
echo "==> Generating predictions WITH external knowledge..."
python3 -u ./src/local_llm_request.py \
    ${common_args} \
    --data_output_path ${data_kg_output_path} \
    --use_knowledge True

echo ""
echo "✅ Predictions with knowledge saved to: ${data_kg_output_path}predict_${mode}.json"

# Run WITHOUT knowledge
echo ""
echo "==> Generating predictions WITHOUT external knowledge..."
python3 -u ./src/local_llm_request.py \
    ${common_args} \
    --data_output_path ${data_output_path} \
    --use_knowledge False

echo ""
echo "✅ Predictions without knowledge saved to: ${data_output_path}predict_${mode}.json"

echo ""
echo "=========================================="
echo "Prediction generation complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Evaluate with knowledge:"
echo "   python3 ./src/evaluation.py --predicted_sql_path ${data_kg_output_path} --ground_truth_path ./data/ --db_root_path ${db_root_path} --data_mode ${mode} --num_cpus 16 --mode_predict gpt --diff_json_path ${eval_path} --mode_gt gt --meta_time_out 30.0"
echo ""
echo "2. Evaluate without knowledge:"
echo "   python3 ./src/evaluation.py --predicted_sql_path ${data_output_path} --ground_truth_path ./data/ --db_root_path ${db_root_path} --data_mode ${mode} --num_cpus 16 --mode_predict gpt --diff_json_path ${eval_path} --mode_gt gt --meta_time_out 30.0"

