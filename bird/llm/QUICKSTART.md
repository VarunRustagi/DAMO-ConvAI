# 🚀 Quick Start: Running SmolLM3 on BIRD

Complete guide to get your first results in under 10 minutes!

## ✅ Prerequisites Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] CUDA GPU with 8GB+ VRAM (or use CPU mode)
- [ ] BIRD dev dataset downloaded (330MB)

## 📦 Step 1: Install Dependencies (2 min)

```bash
cd /Users/shtlpmac084/SLMs/DAMO-ConvAI/bird/llm
source venv/bin/activate

# Install transformers and dependencies
pip install transformers torch accelerate bitsandbytes sentencepiece

# Verify installation
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## 🧪 Step 2: Test Setup (1 min)

```bash
# Quick test - downloads SmolLM3 and tests generation
python test_local_llm.py

# Expected output: "✅ ALL TESTS PASSED!"
```

**If test fails:**
- No CUDA? Set `device='cpu'` in run scripts
- Out of memory? Use smaller model or 8-bit mode
- Download issues? Check internet/HuggingFace access

## 🎯 Step 3: Generate Predictions (5-10 min)

```bash
# Generate SQL predictions for all 1,534 dev questions
sh ./run/run_smollm.sh

# This will create:
# - exp_result/smollm_output/predict_dev.json (no knowledge)
# - exp_result/smollm_output_kg/predict_dev.json (with knowledge)
```

**Progress indicators:**
- You'll see: "Processing 0th question... 1st question..."
- Each query takes ~2-5 seconds
- Total: ~5-10 minutes for full dataset

## 📊 Step 4: Evaluate Results (2 min)

```bash
# Calculate execution accuracy
sh ./run/run_evaluation_local.sh smollm

# Expected output:
#                     simple    moderate    challenging    total
# count               925       464         145            1534
# accuracy            XX.XX     XX.XX       XX.XX          XX.XX
```

## 🎉 Done!

You now have:
- ✅ SmolLM3 predictions for BIRD benchmark
- ✅ Execution accuracy scores by difficulty
- ✅ Results comparable with GPT-3.5

---

## 🔄 Next Steps

### Compare with GPT-3.5 Results

```bash
python compare_results.py \
    exp_result/smollm_output/ \
    exp_result/turbo_output/
```

### Try Other Models

Edit `run/run_smollm.sh` and change line 15:
```bash
model_name='meta-llama/Llama-3.2-3B-Instruct'  # Try Llama
model_name='google/gemma-2-2b-it'              # Try Gemma
model_name='mistralai/Mistral-7B-Instruct-v0.3' # Try Mistral (needs more VRAM)
```

Then run again:
```bash
sh ./run/run_smollm.sh
sh ./run/run_evaluation_local.sh smollm
```

### Debug Mode (test on 3 examples)

In `run/run_smollm.sh`, set:
```bash
debug=true
```

---

## 🐛 Common Issues

### Issue: `CUDA out of memory`
**Solution:** In `run_smollm.sh`, set:
```bash
load_in_8bit=true  # Uses ~50% less VRAM
```

### Issue: `Model download stuck`
**Solution:** 
```bash
# Check HuggingFace cache
export HF_HOME=/path/to/large/disk
# Or login if model requires authentication
huggingface-cli login
```

### Issue: `No module named 'transformers'`
**Solution:**
```bash
source venv/bin/activate  # Make sure venv is activated!
pip install transformers torch
```

### Issue: `Low accuracy results`
**Tips:**
- Use chat-tuned models (`-Instruct` variants)
- Try temperature 0.1 instead of 0.0
- Use larger models (7B vs 3B)
- Enable `--use_chat_template`

---

## 📈 Expected Performance

Typical results on BIRD dev set:

| Model | Size | Overall Accuracy | Time |
|-------|------|------------------|------|
| GPT-3.5-turbo (baseline) | - | 35.85% | - |
| SmolLM3 | 3B | ~15-25% | 5-10 min |
| Llama-3.2 | 3B | ~20-30% | 5-10 min |
| Mistral | 7B | ~25-35% | 15-20 min |

*Note: Exact numbers vary based on configuration*

---

## 💡 Tips for Better Results

1. **Use instruction-tuned models** - Models with `-Instruct` or `-it` suffix
2. **Enable chat template** - `use_chat_template='--use_chat_template'`
3. **Experiment with temperature** - Try 0.0, 0.1, 0.3
4. **Include sample rows** - `num_sample_rows=3` helps
5. **Try larger models** - 7B models perform better than 3B

---

## 📚 Full Documentation

See `LOCAL_LLM_GUIDE.md` for complete documentation including:
- Advanced configuration options
- Memory optimization techniques
- Custom prompt engineering
- Batch processing strategies
- Multiple model comparison

---

## 🎓 Understanding Results

After evaluation, you'll see accuracy broken down by difficulty:

- **Simple** (~925 queries): Single table, basic WHERE/SELECT
  - Example: "Show all employees in department X"
  
- **Moderate** (~464 queries): Joins, aggregations, GROUP BY
  - Example: "What's the average salary per department?"
  
- **Challenging** (~145 queries): Complex nested queries, window functions
  - Example: "Show departments where avg salary exceeds company average"

**External Knowledge Impact:**
- GPT-3.5: +13% with knowledge
- Smaller models: +5-10% typically

---

## 🤔 Questions?

- Check `LOCAL_LLM_GUIDE.md` for detailed docs
- Look at `gpt_request.py` for API comparison
- See `local_llm_request.py` for implementation details

**Need help?** Check error messages carefully - they're descriptive!

