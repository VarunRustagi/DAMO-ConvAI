# Local LLM Integration Guide for BIRD Benchmark

This guide explains how to use local HuggingFace models (like SmolLM3, Llama, Mistral) for Text-to-SQL generation on the BIRD benchmark.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd /Users/shtlpmac084/SLMs/DAMO-ConvAI/bird/llm
source venv/bin/activate
pip install transformers torch accelerate bitsandbytes sentencepiece
```

### 2. Run SmolLM3
```bash
sh ./run/run_smollm.sh
```

### 3. Evaluate Results
```bash
sh ./run/run_evaluation_local.sh smollm
```

That's it! 🎉

---

## 📁 File Structure

```
llm/
├── src/
│   ├── local_llm_request.py       # NEW - Local LLM inference script
│   ├── gpt_request.py              # Existing - OpenAI API script
│   └── evaluation.py               # Existing - Evaluation script
├── run/
│   ├── run_smollm.sh               # NEW - Run SmolLM3
│   ├── run_local_llm_template.sh   # NEW - Template for other models
│   ├── run_evaluation_local.sh     # NEW - Evaluate local LLM results
│   ├── run_gpt.sh                  # Existing - Run GPT models
│   └── run_evaluation.sh           # Existing - Full evaluation
├── exp_result/
│   ├── smollm_output/              # SmolLM3 predictions (no knowledge)
│   ├── smollm_output_kg/           # SmolLM3 predictions (with knowledge)
│   ├── turbo_output/               # GPT-3.5 predictions (no knowledge)
│   └── turbo_output_kg/            # GPT-3.5 predictions (with knowledge)
└── data/
    ├── dev.json                    # Questions + difficulty + evidence
    ├── dev_gold.sql                # Ground truth SQL
    └── dev_databases/              # SQLite databases
```

---

## 🎯 Supported Models

The system supports any HuggingFace Causal LM model. Examples:

### Small Models (3B or less)
- ✅ **SmolLM3-3B** - `HuggingFaceTB/SmolLM3-3B` (Recommended for testing)
- ✅ **Llama-3.2-3B** - `meta-llama/Llama-3.2-3B-Instruct`
- ✅ **Gemma-2-2B** - `google/gemma-2-2b-it`
- ✅ **Phi-3-mini** - `microsoft/Phi-3-mini-4k-instruct`

### Large Models (7B+) - Requires more VRAM
- ✅ **Llama-3.2-7B** - `meta-llama/Llama-3.2-7B-Instruct`
- ✅ **Mistral-7B** - `mistralai/Mistral-7B-Instruct-v0.3`
- ✅ **Qwen-7B** - `Qwen/Qwen2.5-7B-Instruct`

---

## 📖 Usage Guide

### Running SmolLM3 (Default)

```bash
cd /Users/shtlpmac084/SLMs/DAMO-ConvAI/bird/llm
source venv/bin/activate

# Generate predictions
sh ./run/run_smollm.sh

# Evaluate predictions
sh ./run/run_evaluation_local.sh smollm
```

### Running Other Models

**Option 1: Modify `run_smollm.sh`**

Edit line 15:
```bash
model_name='meta-llama/Llama-3.2-3B-Instruct'  # Change this
```

**Option 2: Use the Template**

```bash
cp ./run/run_local_llm_template.sh ./run/run_llama.sh
# Edit run_llama.sh and change model_name
sh ./run/run_llama.sh
```

**Option 3: Direct Command Line**

```bash
python3 ./src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name "meta-llama/Llama-3.2-3B-Instruct" \
    --data_output_path ./exp_result/llama_output/ \
    --use_knowledge False \
    --mode dev \
    --device cuda \
    --use_chat_template
```

---

## ⚙️ Configuration Options

### Model Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_name` | `HuggingFaceTB/SmolLM3-3B` | HuggingFace model identifier |
| `--device` | `cuda` | Device: `cuda` or `cpu` |
| `--load_in_8bit` | `false` | Use 8-bit quantization (saves 50% VRAM) |

### Generation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--max_new_tokens` | `512` | Max tokens to generate (SQL queries ~100-300) |
| `--temperature` | `0.0` | Sampling temperature (0 = greedy/deterministic) |
| `--num_sample_rows` | `3` | Number of example rows in schema |
| `--use_chat_template` | flag | Use chat template formatting |

### Data Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--use_knowledge` | `False` | Include external knowledge evidence |
| `--mode` | `dev` | Dataset: `dev` or `test` |
| `--debug` | flag | Test on first 3 examples only |

---

## 💾 Memory Requirements

| Model Size | VRAM (FP16) | VRAM (8-bit) | CPU RAM |
|------------|-------------|--------------|---------|
| 2-3B       | ~6-8 GB     | ~3-4 GB      | ~12 GB  |
| 7B         | ~14-16 GB   | ~7-8 GB      | ~28 GB  |
| 13B        | ~26-28 GB   | ~13-14 GB    | ~52 GB  |

**Tips:**
- Use `--load_in_8bit` for large models
- Use `--device cpu` if no GPU available (slow but works)
- Close other applications to free memory

---

## 🐛 Debug Mode

Test on 3 examples only (fast):

```bash
# In run_smollm.sh, set:
debug=true

# Or use command line:
python3 ./src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./exp_result/debug_output/ \
    --mode dev \
    --debug
```

---

## 📊 Expected Results Format

### Output File: `predict_dev.json`

```json
{
    "0": "SELECT MAX(`Percent (%) Eligible Free (K-12)`) FROM frpm WHERE `County Name` = 'Alameda'\t----- bird -----\tcalifornia_schools",
    "1": "SELECT School, District FROM schools WHERE City = 'Fresno'\t----- bird -----\tcalifornia_schools",
    ...
}
```

**Format:** `"SQL query\t----- bird -----\tdb_name"`

---

## 🔬 Evaluation Metrics

After running evaluation, you'll see:

```
                    simple               moderate             challenging          total               
count               925                  464                  145                  1534                
======================================    ACCURACY    =====================================
accuracy            XX.XX                XX.XX                XX.XX                XX.XX
```

- **Simple**: Basic single-table queries
- **Moderate**: Multi-table joins, aggregations
- **Challenging**: Complex nested queries, window functions

---

## 🔧 Troubleshooting

### Issue: CUDA Out of Memory

**Solutions:**
1. Use 8-bit quantization: `load_in_8bit=true`
2. Reduce sample rows: `num_sample_rows=1`
3. Use smaller model
4. Use CPU: `device='cpu'`

### Issue: Model Download Fails

**Solutions:**
1. Check internet connection
2. Set HuggingFace cache: `export HF_HOME=/path/to/cache`
3. Login to HF: `huggingface-cli login`

### Issue: SQL Extraction Errors

The script extracts SQL from potentially verbose responses. If extraction fails, check:
- Model output in console
- Adjust `extract_sql_from_response()` in `local_llm_request.py`

### Issue: Low Accuracy

**Tips to improve:**
1. Use chat models with `--use_chat_template`
2. Try temperature=0.1 instead of 0.0
3. Increase `max_new_tokens`
4. Add few-shot examples (modify prompt functions)
5. Use larger models (7B vs 3B)

---

## 🎓 Advanced: Comparing Multiple Models

### 1. Generate predictions for multiple models

```bash
# SmolLM3
sh ./run/run_smollm.sh

# Llama (create custom script)
# Modify model_name in template and run
```

### 2. Evaluate all models

```bash
sh ./run/run_evaluation_local.sh smollm
sh ./run/run_evaluation_local.sh llama
sh ./run/run_evaluation_local.sh mistral
```

### 3. Compare results

Create a simple comparison script or manually compare the accuracy outputs.

---

## 📝 Key Differences: Local LLM vs GPT API

| Aspect | GPT API | Local LLM |
|--------|---------|-----------|
| **Cost** | Pay per token | Free (one-time compute) |
| **Speed** | Fast (parallel) | Slower (sequential) |
| **Privacy** | Data sent to OpenAI | Fully local |
| **Customization** | Limited | Full control |
| **Setup** | API key only | Model download + GPU |
| **Reproducibility** | Good | Excellent (deterministic) |

---

## 🚀 Next Steps

1. **Test SmolLM3 first** - Quick sanity check
2. **Compare with GPT results** - See performance gap
3. **Try larger models** - Llama-7B, Mistral-7B
4. **Experiment with prompts** - Modify `generate_combined_prompts_one()`
5. **Fine-tune models** - Use `../finetuning/` for better accuracy

---

## 📚 References

- **BIRD Benchmark**: https://bird-bench.github.io/
- **SmolLM3**: https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- **Transformers**: https://huggingface.co/docs/transformers/

---

## 🤝 Contributing

To add support for new model types:
1. Modify `generate_sql_with_local_llm()` in `local_llm_request.py`
2. Add model-specific prompt formatting
3. Update this guide with examples

---

**Questions?** Check the existing `gpt_request.py` for reference implementation patterns.

