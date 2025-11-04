#!/usr/bin/env python3
"""
Compare results from different models on BIRD benchmark
Usage: python compare_results.py model1_output/ model2_output/ ...
"""

import json
import sys
import os
from typing import Dict, List

def load_predictions(path: str) -> Dict:
    """Load prediction file"""
    pred_file = os.path.join(path, 'predict_dev.json')
    if not os.path.exists(pred_file):
        print(f"⚠️  Warning: {pred_file} not found")
        return {}
    
    with open(pred_file, 'r') as f:
        return json.load(f)

def extract_sql(formatted_string: str) -> str:
    """Extract SQL from formatted prediction string"""
    if '\t----- bird -----\t' in formatted_string:
        return formatted_string.split('\t----- bird -----\t')[0]
    return formatted_string

def compare_models(model_paths: List[str]):
    """Compare predictions from multiple models"""
    
    print("=" * 80)
    print("BIRD Benchmark - Model Comparison")
    print("=" * 80)
    print()
    
    # Load all predictions
    all_predictions = {}
    for path in model_paths:
        model_name = os.path.basename(path.rstrip('/'))
        predictions = load_predictions(path)
        if predictions:
            all_predictions[model_name] = predictions
            print(f"✅ Loaded {model_name}: {len(predictions)} predictions")
        else:
            print(f"❌ Failed to load {model_name}")
    
    if len(all_predictions) < 2:
        print("\n❌ Need at least 2 models to compare")
        return
    
    print()
    print("-" * 80)
    print("Sample Predictions (First 3 queries)")
    print("-" * 80)
    
    # Show first 3 predictions
    for i in range(min(3, len(list(all_predictions.values())[0]))):
        print(f"\n📝 Query {i}:")
        for model_name, predictions in all_predictions.items():
            sql = extract_sql(predictions.get(str(i), "N/A"))
            print(f"  {model_name:20} {sql[:60]}...")
    
    print()
    print("-" * 80)
    print("Agreement Analysis")
    print("-" * 80)
    
    # Calculate agreement
    model_names = list(all_predictions.keys())
    if len(model_names) == 2:
        model1, model2 = model_names
        pred1, pred2 = all_predictions[model1], all_predictions[model2]
        
        same_count = 0
        total = len(pred1)
        
        for key in pred1.keys():
            sql1 = extract_sql(pred1[key])
            sql2 = extract_sql(pred2.get(key, ""))
            if sql1.strip().lower() == sql2.strip().lower():
                same_count += 1
        
        agreement = (same_count / total) * 100
        print(f"\n{model1} vs {model2}:")
        print(f"  Same predictions: {same_count}/{total} ({agreement:.2f}%)")
        print(f"  Different predictions: {total - same_count}/{total} ({100-agreement:.2f}%)")
    
    print()
    print("=" * 80)
    print("💡 To see full evaluation metrics, run:")
    print()
    for model_name in all_predictions.keys():
        print(f"  sh ./run/run_evaluation_local.sh {model_name.replace('_output', '').replace('_output_kg', '')}")
    print()

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python compare_results.py model1_output/ model2_output/ [model3_output/ ...]")
        print()
        print("Example:")
        print("  python compare_results.py exp_result/smollm_output/ exp_result/turbo_output/")
        sys.exit(1)
    
    compare_models(sys.argv[1:])

