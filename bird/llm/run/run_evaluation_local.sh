#!/bin/bash
# Evaluate local LLM predictions (EX only, fast)
# Usage: ./run_evaluation_local.sh <model_nickname>
# Example: ./run_evaluation_local.sh smollm

# ============================================================================
# Configuration
# ============================================================================
model_nickname=${1:-"smollm"}  # Default to "smollm" if no argument provided

db_root_path='./data/dev_databases/'
data_mode='dev'
diff_json_path='./data/dev.json'
predicted_sql_path_kg="./exp_result/${model_nickname}_output_kg/"
predicted_sql_path="./exp_result/${model_nickname}_output/"
ground_truth_path='./data/'
num_cpus=16
meta_time_out=30.0
mode_gt='gt'
mode_predict='gpt'

# ============================================================================
# Run Evaluations
# ============================================================================

echo "=========================================="
echo "Evaluating ${model_nickname} predictions"
echo "=========================================="

# Check if prediction files exist
if [ ! -f "${predicted_sql_path_kg}predict_${data_mode}.json" ]; then
    echo "❌ Error: Predictions with knowledge not found at ${predicted_sql_path_kg}"
    exit 1
fi

if [ ! -f "${predicted_sql_path}predict_${data_mode}.json" ]; then
    echo "❌ Error: Predictions without knowledge not found at ${predicted_sql_path}"
    exit 1
fi

echo ""
echo "==> Evaluating WITH external knowledge (EX accuracy)..."
python3 -u ./src/evaluation.py \
    --db_root_path ${db_root_path} \
    --predicted_sql_path ${predicted_sql_path_kg} \
    --data_mode ${data_mode} \
    --ground_truth_path ${ground_truth_path} \
    --num_cpus ${num_cpus} \
    --mode_gt ${mode_gt} \
    --mode_predict ${mode_predict} \
    --diff_json_path ${diff_json_path} \
    --meta_time_out ${meta_time_out}

echo ""
echo "==> Evaluating WITHOUT external knowledge (EX accuracy)..."
python3 -u ./src/evaluation.py \
    --db_root_path ${db_root_path} \
    --predicted_sql_path ${predicted_sql_path} \
    --data_mode ${data_mode} \
    --ground_truth_path ${ground_truth_path} \
    --num_cpus ${num_cpus} \
    --mode_gt ${mode_gt} \
    --mode_predict ${mode_predict} \
    --diff_json_path ${diff_json_path} \
    --meta_time_out ${meta_time_out}

echo ""
echo "=========================================="
echo "✅ Evaluation complete for ${model_nickname}!"
echo "=========================================="
echo ""
echo "Note: VES (efficiency) evaluation skipped (takes 30-60 min)."
echo "To run VES, use: ./run/run_evaluation_ves.sh"

