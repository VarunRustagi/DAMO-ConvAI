# 🚀 Google Colab Setup Guide for BIRD + SmolLM3

Run SmolLM3-3B on BIRD benchmark using Google Colab's free T4 GPU.

**Time on T4 GPU:** 2-3 hours for full dev set (vs 3-4 DAYS on CPU!)

---

## 📋 Prerequisites

1. Google account
2. Files from your local setup:
   - `src/local_llm_request.py` 
   - `src/evaluation.py`
3. BIRD dev dataset (download from https://bird-bench.github.io/)

---

## 🎯 Step-by-Step Setup

### 1️⃣ Create New Colab Notebook

Go to: https://colab.research.google.com/

Click: **New Notebook**

### 2️⃣ Enable T4 GPU

```
Runtime → Change runtime type → Hardware accelerator: T4 GPU → Save
```

### 3️⃣ Verify GPU

Run this cell:

```python
import torch
if torch.cuda.is_available():
    print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("❌ No GPU! Enable it: Runtime → Change runtime type → T4 GPU")
```

Expected output:
```
✅ GPU: Tesla T4
   VRAM: 15.0 GB
```

---

## 4️⃣ Install Dependencies

```python
!pip install -q transformers accelerate sentencepiece func_timeout
```

---

## 5️⃣ Upload Files

### Option A: Direct Upload (Recommended)

1. Click the **folder icon** 📁 on the left sidebar
2. Create folder structure:
   ```
   bird/
   ├── src/
   │   ├── local_llm_request.py  ← Upload from your machine
   │   └── evaluation.py          ← Upload from your machine
   └── data/
       ├── dev.json               ← Download from BIRD website
       ├── dev_gold.sql           ← Download from BIRD website
       └── dev_databases/         ← Download from BIRD website
   ```

3. Upload files using the upload button

### Option B: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')

# If you've uploaded BIRD data to Drive
!cp -r /content/drive/MyDrive/bird_data/* ./bird/data/
!cp /content/drive/MyDrive/bird_scripts/*.py ./bird/src/
```

---

## 6️⃣ Verify Files

```python
import os
import json

%cd bird

checks = {
    "local_llm_request.py": os.path.exists("src/local_llm_request.py"),
    "evaluation.py": os.path.exists("src/evaluation.py"),
    "dev.json": os.path.exists("data/dev.json"),
    "dev_gold.sql": os.path.exists("data/dev_gold.sql"),
    "dev_databases": os.path.isdir("data/dev_databases")
}

for name, exists in checks.items():
    status = "✅" if exists else "❌"
    print(f"{status} {name}")

if all(checks.values()):
    with open("data/dev.json", 'r') as f:
        data = json.load(f)
    print(f"\n🎉 Ready! Found {len(data)} questions")
```

---

## 7️⃣ Run Inference

### Test Mode (3 queries, ~2 minutes)

```python
!python src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./results/test/ \
    --use_knowledge False \
    --mode dev \
    --device cuda \
    --max_new_tokens 256 \
    --temperature 0.0 \
    --num_sample_rows 3 \
    --use_chat_template \
    --debug
```

**Expected:** ~40 seconds per query on T4 GPU

### Full Run WITHOUT Knowledge (~1.5 hours)

```python
!python src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./results/smollm_output/ \
    --use_knowledge False \
    --mode dev \
    --device cuda \
    --max_new_tokens 512 \
    --temperature 0.0 \
    --num_sample_rows 3 \
    --use_chat_template
```

### Full Run WITH Knowledge (~1.5 hours)

```python
!python src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./results/smollm_output_kg/ \
    --use_knowledge True \
    --mode dev \
    --device cuda \
    --max_new_tokens 512 \
    --temperature 0.0 \
    --num_sample_rows 3 \
    --use_chat_template
```

---

## 8️⃣ Evaluate Results

### Without Knowledge

```python
!python src/evaluation.py \
    --db_root_path ./data/dev_databases/ \
    --predicted_sql_path ./results/smollm_output/ \
    --data_mode dev \
    --ground_truth_path ./data/ \
    --num_cpus 2 \
    --mode_gt gt \
    --mode_predict gpt \
    --diff_json_path ./data/dev.json \
    --meta_time_out 30.0
```

### With Knowledge

```python
!python src/evaluation.py \
    --db_root_path ./data/dev_databases/ \
    --predicted_sql_path ./results/smollm_output_kg/ \
    --data_mode dev \
    --ground_truth_path ./data/ \
    --num_cpus 2 \
    --mode_gt gt \
    --mode_predict gpt \
    --diff_json_path ./data/dev.json \
    --meta_time_out 30.0
```

---

## 9️⃣ Download Results

```python
# Zip results
!zip -r smollm_results.zip results/

# Download
from google.colab import files
files.download('smollm_results.zip')
```

---

## 📊 Expected Results

You'll see output like:

```
                    simple    moderate    challenging    total
count               925       464         145            1534
accuracy            XX.XX     XX.XX       XX.XX          XX.XX
```

### Comparison:
| Model | Overall | Simple | Moderate | Challenging |
|-------|---------|--------|----------|-------------|
| GPT-3.5 (with KG) | 35.85% | 46.70% | 20.47% | 15.86% |
| GPT-3.5 (no KG) | 22.75% | 31.57% | 10.13% | 6.90% |
| SmolLM3 (yours) | ? | ? | ? | ? |

---

## ⏱️ Time Estimates (T4 GPU)

| Task | Queries | Time |
|------|---------|------|
| Test (debug) | 3 | 2-3 min |
| Full (no knowledge) | 1,534 | 1-1.5 hours |
| Full (with knowledge) | 1,534 | 1-1.5 hours |
| **Total** | **3,068** | **~2.5-3 hours** |

**CPU would take:** 3-4 DAYS! 😱

---

## 💡 Pro Tips

### 1. Monitor GPU Usage

```python
!nvidia-smi
```

### 2. Save Intermediate Results

```python
# Save to Google Drive periodically
!cp -r results/ /content/drive/MyDrive/bird_results/
```

### 3. Handle Colab Timeouts

Colab free tier disconnects after:
- **12 hours idle**
- **90 minutes if not interacted with**

**Solution:** Click the screen or run a cell occasionally

### 4. Use Colab Pro (if needed)

- **Colab Pro**: $10/month, 24-hour sessions, better GPUs
- **Colab Pro+**: $50/month, background execution

### 5. Checkpoint Strategy

Split into smaller chunks:

```python
# Process first 500 queries
# Save results
# Process next 500 queries
# Merge results
```

---

## 🐛 Troubleshooting

### Issue: "CUDA out of memory"

**Solution:**
```python
# Reduce batch size or tokens
--max_new_tokens 256  # instead of 512
```

### Issue: "Disconnected from runtime"

**Solutions:**
1. Keep browser tab active
2. Click the screen occasionally  
3. Upgrade to Colab Pro

### Issue: "Files disappeared"

Colab resets file system on disconnect.

**Solution:** Save to Google Drive regularly

### Issue: "Slow uploads"

BIRD dataset is 330MB, upload can be slow.

**Solution:** 
1. Upload to Google Drive first
2. Mount Drive in Colab
3. Copy files (faster)

---

## 📦 Complete Colab Cell Script

Copy-paste this entire script into one cell:

```python
# ============================================================
# BIRD + SmolLM3 - Complete Pipeline
# ============================================================

# 1. Check GPU
import torch
print("GPU:", "✅" if torch.cuda.is_available() else "❌")

# 2. Install deps
!pip install -q transformers accelerate sentencepiece func_timeout

# 3. Verify files (assumes you uploaded already)
import os
os.chdir('/content/bird')  # Adjust if needed

# 4. TEST RUN (3 queries)
!python src/local_llm_request.py \
    --eval_path ./data/dev.json \
    --db_root_path ./data/dev_databases/ \
    --model_name HuggingFaceTB/SmolLM3-3B \
    --data_output_path ./results/test/ \
    --use_knowledge False \
    --mode dev \
    --device cuda \
    --debug

print("\n✅ Test complete! If successful, proceed to full run")

# 5. FULL RUN - uncomment when ready
# !python src/local_llm_request.py \
#     --eval_path ./data/dev.json \
#     --db_root_path ./data/dev_databases/ \
#     --model_name HuggingFaceTB/SmolLM3-3B \
#     --data_output_path ./results/smollm_output/ \
#     --use_knowledge False \
#     --mode dev \
#     --device cuda

# 6. EVALUATE
# !python src/evaluation.py \
#     --db_root_path ./data/dev_databases/ \
#     --predicted_sql_path ./results/smollm_output/ \
#     --data_mode dev \
#     --ground_truth_path ./data/ \
#     --diff_json_path ./data/dev.json
```

---

## 🎓 Next Steps

1. **Run test first** (3 queries) to verify everything works
2. **Start full run** when confirmed
3. **Monitor progress** (check console output)
4. **Download results** when complete
5. **Compare with GPT-3.5** baseline

---

## 📚 Additional Resources

- **BIRD Website**: https://bird-bench.github.io/
- **SmolLM3**: https://huggingface.co/HuggingFaceTB/SmolLM3-3B
- **Colab Docs**: https://colab.research.google.com/notebooks/
- **Local Setup Guide**: See `LOCAL_LLM_GUIDE.md`

---

## ✅ Checklist

- [ ] Created Colab notebook
- [ ] Enabled T4 GPU
- [ ] Installed dependencies
- [ ] Uploaded `local_llm_request.py`
- [ ] Uploaded `evaluation.py`
- [ ] Uploaded BIRD dev dataset
- [ ] Ran test (3 queries)
- [ ] Started full run
- [ ] Downloaded results
- [ ] Compared with GPT baseline

---

**Questions?** Check the `LOCAL_LLM_GUIDE.md` or open an issue on GitHub!

**Happy benchmarking!** 🚀

