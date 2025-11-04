# Kaggle Setup Guide for BIRD Benchmark (T4x2)

## Overview

Kaggle provides:
- 🎮 **T4x2 GPUs**: Two NVIDIA T4 GPUs (30 GB VRAM total)
- ⏱️ **9-hour runtime limit** per session
- 💾 **20 GB disk space** for `/kaggle/working/`
- 📊 **Persistent output**: Save checkpoints as output datasets

## Quick Start (TL;DR)

```python
# 1. Upload dev.zip to Kaggle Dataset named "bird-dev-data"
# 2. Create notebook with T4x2 GPU
# 3. Run these cells:

# Setup
!pip install -q transformers torch tqdm
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd /kaggle/working/DAMO-ConvAI/bird/llm
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/
!mkdir -p /kaggle/working/{checkpoints,results}

# Run
!python src/local_llm_request.py \
  --eval_path /kaggle/working/dev.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/run.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

**That's it!** Results will be in `/kaggle/working/results/` and saved when you commit the notebook.

## File Structure in Kaggle

```
/kaggle/
├── input/                    # READ-ONLY datasets
│   └── your-dataset/        # Your uploaded BIRD data
├── working/                  # TEMPORARY (9 hours)
│   ├── checkpoints/         # Save checkpoints here
│   └── results/             # Save results here
└── temp/                    # System temp files
```

⚠️ **Important**: `/kaggle/working/` is lost after session ends UNLESS you save it as output!

## Persistence Strategy

### Option 1: Output Datasets (Recommended)

Kaggle allows you to save `/kaggle/working/` as an output dataset for future sessions.

**Workflow:**
1. Run notebook with checkpoints saved to `/kaggle/working/checkpoints/`
2. Click "Save Version" → Session outputs are saved
3. Next session: Add your previous output as input dataset
4. Resume from checkpoint

### Option 2: External Storage

Upload checkpoint to external storage (Kaggle → Download → Upload to cloud).

---

## Complete Setup Guide

### Step 1: Create Input Dataset

#### Upload BIRD Data to Kaggle

**Option A: Upload Zip File (Recommended - Faster)**

1. Download BIRD dev set locally first:
```bash
wget https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
# Keep it as zip - don't unzip yet!
```

2. Create Kaggle Dataset:
   - Go to Kaggle.com → Datasets → New Dataset
   - Upload `dev.zip` file (~76 MB, much faster than uploading 1000+ files)
   - Name it: `bird-dev-data`
   - Make it public or private

**Benefits:** Single file upload is much faster than uploading the entire `dev_databases` folder with 1000+ files!

**Option B: Upload Unzipped Files**

1. Download and unzip BIRD dev set locally:
```bash
wget https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
unzip dev.zip
```

2. Create Kaggle Dataset:
   - Go to Kaggle.com → Datasets → New Dataset
   - Upload `dev.json`, `dev_gold.sql`, and `dev_databases/` folder
   - Name it: `bird-dev-data`
   - Make it public or private

### Step 2: Create Kaggle Notebook

1. New Notebook → Select **GPU T4 x2**
2. Add your dataset: Add Data → Search "bird-dev-data" → Add
3. Settings:
   - ✅ **GPU**: T4 x2
   - ✅ **Persistence**: Enable Internet (for downloading models)
   - ✅ **Environment**: Python

### Step 3: Initial Setup Cell

```python
# Check GPU availability
!nvidia-smi

# Install dependencies
!pip install -q transformers torch tqdm

# Clone repository
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd /kaggle/working/DAMO-ConvAI/bird/llm

# Create checkpoint directory
!mkdir -p /kaggle/working/checkpoints
!mkdir -p /kaggle/working/results

# Unzip BIRD data (if you uploaded dev.zip)
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/
!ls /kaggle/working/dev_databases/

# If you uploaded unzipped files instead, symlink them:
# !ln -s /kaggle/input/bird-dev-data/dev_databases /kaggle/working/dev_databases
# !ln -s /kaggle/input/bird-dev-data/dev.json /kaggle/working/dev.json
# !ln -s /kaggle/input/bird-dev-data/dev_gold.sql /kaggle/working/dev_gold.sql
```

### Step 4: Run with Single GPU

```python
# Single GPU run (simpler, recommended to start)
!python src/local_llm_request.py \
  --eval_path /kaggle/working/dev.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --device cuda \
  --checkpoint_path /kaggle/working/checkpoints/smollm3_dev.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

### Step 5: Save Session Output

1. **Commit & Run** (top right)
2. All files in `/kaggle/working/` are saved as output
3. After completion, go to **Output** tab to download results

---

## Using T4x2 (Both GPUs)

### Option A: Run Two Separate Processes (Parallel)

Split the dataset and run both GPUs simultaneously:

```python
# Cell 1: Prepare split datasets
import json

# Load full dataset (from unzipped data)
with open('/kaggle/working/dev.json', 'r') as f:
    full_data = json.load(f)

# Split in half
mid = len(full_data) // 2
data_gpu0 = full_data[:mid]
data_gpu1 = full_data[mid:]

# Save splits
with open('/kaggle/working/dev_part1.json', 'w') as f:
    json.dump(data_gpu0, f)

with open('/kaggle/working/dev_part2.json', 'w') as f:
    json.dump(data_gpu1, f)

print(f"Part 1: {len(data_gpu0)} questions (GPU 0)")
print(f"Part 2: {len(data_gpu1)} questions (GPU 1)")
```

```bash
# Cell 2: Run GPU 0 in background
CUDA_VISIBLE_DEVICES=0 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_part1.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/gpu0/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/part1.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev &

# Run GPU 1 in foreground
CUDA_VISIBLE_DEVICES=1 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_part2.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/gpu1/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/part2.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev

# Wait for both to complete
wait
```

```python
# Cell 3: Merge results
import json

# Load both result files
with open('/kaggle/working/results/gpu0/predict_dev.json', 'r') as f:
    results_gpu0 = json.load(f)

with open('/kaggle/working/results/gpu1/predict_dev.json', 'r') as f:
    results_gpu1 = json.load(f)

# Merge (adjust indices for second part)
merged_results = {}
for idx, sql in results_gpu0.items():
    merged_results[int(idx)] = sql

offset = len(results_gpu0)
for idx, sql in results_gpu1.items():
    merged_results[int(idx) + offset] = sql

# Save merged results
with open('/kaggle/working/results/predict_dev_merged.json', 'w') as f:
    json.dump(merged_results, f, indent=4)

print(f"✅ Merged {len(merged_results)} total results")
```

**Time Estimate with T4x2 Parallel:**
- Full dev set (1,534 questions): **1-2 hours** (vs 2-4 hours single GPU)

### Option B: Single Process (Simpler)

Use default single GPU mode - the script doesn't natively support multi-GPU:

```bash
# Uses only GPU 0 by default
!python src/local_llm_request.py \
  --eval_path /kaggle/working/dev.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/run.json \
  --checkpoint_interval 100 \
  --use_chat_template
```

---

## Resume from Previous Session

### Step 1: Add Previous Output as Input

1. Go to your previous notebook version
2. **Output** tab → Find your checkpoint file
3. **New Notebook** → Add Data → Select "Your Previous Output"

### Step 2: Copy Checkpoint to Working Directory

```python
# Copy checkpoint from previous session's output
!cp /kaggle/input/your-previous-run/checkpoints/smollm3_dev.json \
   /kaggle/working/checkpoints/smollm3_dev.json

# Verify
import json
with open('/kaggle/working/checkpoints/smollm3_dev.json', 'r') as f:
    checkpoint = json.load(f)
print(f"Resuming from: {checkpoint['total_completed']} completed questions")
```

### Step 3: Unzip Data Again

```python
# Unzip data in new session
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/
```

### Step 4: Run Same Command

```python
# Same command as before - it will auto-resume!
!python src/local_llm_request.py \
  --eval_path /kaggle/working/dev.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/smollm3_dev.json \
  --checkpoint_interval 100 \
  --use_chat_template
```

---

## Complete Kaggle Notebook Template

### 🔧 Setup Cell
```python
# Check GPUs
!nvidia-smi

# Install dependencies
!pip install -q transformers torch tqdm accelerate bitsandbytes

# Clone repo
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd /kaggle/working/DAMO-ConvAI/bird/llm

# Create directories
!mkdir -p /kaggle/working/checkpoints
!mkdir -p /kaggle/working/results

# Unzip BIRD data
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/

# Verify data
!ls /kaggle/working/dev_databases/ | head -5
!ls /kaggle/working/*.json
```

### 🚀 Run Experiment Cell
```python
!python src/local_llm_request.py \
  --eval_path /kaggle/working/dev.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/smollm3_dev.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

### 📊 Progress Monitor Cell (Run Anytime)
```python
import json
import os

checkpoint_path = '/kaggle/working/checkpoints/smollm3_dev.json'

if os.path.exists(checkpoint_path):
    with open(checkpoint_path, 'r') as f:
        checkpoint = json.load(f)
    
    total = checkpoint['total_completed']
    total_questions = 1534  # BIRD dev set size
    percent = (total / total_questions) * 100
    
    print(f"✅ Progress: {total}/{total_questions} questions ({percent:.1f}%)")
    print(f"📊 Last completed: Question {checkpoint['last_completed_idx']}")
    
    # Estimate time remaining (7 seconds per question average)
    remaining = total_questions - total
    est_minutes = (remaining * 7) / 60
    print(f"⏱️  Estimated time remaining: {est_minutes:.1f} minutes")
else:
    print("❌ No checkpoint found yet")
```

### 💾 Save & Download Cell
```python
# Check output files
!ls -lh /kaggle/working/checkpoints/
!ls -lh /kaggle/working/results/

# View final results summary
import json
result_file = '/kaggle/working/results/predict_dev.json'
if os.path.exists(result_file):
    with open(result_file, 'r') as f:
        results = json.load(f)
    print(f"✅ Generated {len(results)} SQL predictions")
    
    # Show first prediction
    print("\nFirst prediction:")
    print(results['0'][:200] + "...")
else:
    print("⏳ Results not ready yet")
```

---

## Kaggle vs Colab Comparison

| Feature | Kaggle | Google Colab |
|---------|--------|--------------|
| **GPU** | T4 x2 (30 GB) | T4 (16 GB) |
| **Runtime** | 9 hours | 12 hours (free) |
| **Persistence** | Output datasets | Google Drive |
| **Setup** | More complex | Simpler |
| **Speed** | 2x faster (parallel) | Baseline |
| **Best for** | Full runs | Quick experiments |

---

## Time Estimates for T4x2

### Single GPU Mode (Using One T4)
- Full dev set (1,534 questions): **2-4 hours**
- With SmolLM3-3B: ~7 seconds/question average

### Dual GPU Mode (Parallel Processing)
- Full dev set (1,534 questions): **1-2 hours**
- Each GPU processes ~767 questions
- Effectively doubles throughput

---

## Troubleshooting

### "Zip file not found" or "Can't find dev.json"

**Problem:** Data paths are incorrect

**Solution:**
```python
# Check if zip was uploaded correctly
!ls /kaggle/input/bird-dev-data/

# Unzip again
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/

# Verify unzipped files
!ls /kaggle/working/*.json
!ls /kaggle/working/dev_databases/ | head
```

### "Out of memory" error

**Solutions:**
```python
# Use 8-bit quantization
--load_in_8bit

# Reduce context size
--num_sample_rows 1  # Instead of 3

# Use smaller model
--model_name HuggingFaceTB/SmolLM3-1.7B
```

### "Checkpoint not found" after resuming

**Problem:** Forgot to add previous output as input dataset

**Solution:**
1. Go to Data → Add Input → Your Datasets → Your Previous Notebook Output
2. Copy checkpoint from input to working:
```python
!cp /kaggle/input/previous-run-output/checkpoints/*.json \
   /kaggle/working/checkpoints/
```

### Session timeout before completion

**Solutions:**
1. ✅ Use checkpoints (every 50-100 questions)
2. ✅ Use dual GPU mode for faster completion
3. ✅ Run smaller batches (use `--debug` to test first)

### Can't see both GPUs

```python
# Check if both visible
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
print(f"GPU 0: {torch.cuda.get_device_name(0)}")
print(f"GPU 1: {torch.cuda.get_device_name(1)}")
```

If only one GPU shows, verify notebook settings have **T4 x2** selected.

---

## Recommended Workflow

### For First-Time Users (Conservative)
```python
# Test with debug mode first (3 questions)
!python src/local_llm_request.py \
  --eval_path /kaggle/input/bird-dev-data/dev.json \
  --db_root_path /kaggle/input/bird-dev-data/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/test.json \
  --checkpoint_interval 1 \
  --use_chat_template \
  --debug

# If successful, run full experiment
# (remove --debug flag)
```

### For Experienced Users (Optimal)
```python
# Dual GPU parallel processing for maximum speed
# Follow "Option A: Run Two Separate Processes" above
# Expected completion: 1-2 hours for full dev set
```

---

## Best Practices

1. ✅ **Always use checkpoints** (`--checkpoint_interval 50-100`)
2. ✅ **Test with `--debug` first** (3 questions)
3. ✅ **Monitor progress** with progress checker cell
4. ✅ **Save session output** before closing
5. ✅ **Use dual GPU** for faster completion
6. ✅ **Check GPU memory** with `nvidia-smi` periodically

---

## Example: Complete 1-Hour Run

Using dual GPU mode, you can complete the full BIRD dev set in ~1 hour:

```python
# ===== SETUP =====
!pip install -q transformers torch tqdm
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd /kaggle/working/DAMO-ConvAI/bird/llm
!mkdir -p /kaggle/working/{checkpoints,results/{gpu0,gpu1}}

# Unzip data
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/

# ===== SPLIT DATA =====
import json
with open('/kaggle/working/dev.json', 'r') as f:
    data = json.load(f)
mid = len(data) // 2
with open('/kaggle/working/dev_p1.json', 'w') as f:
    json.dump(data[:mid], f)
with open('/kaggle/working/dev_p2.json', 'w') as f:
    json.dump(data[mid:], f)

# ===== RUN BOTH GPUS =====
%%bash
cd /kaggle/working/DAMO-ConvAI/bird/llm

# GPU 0 (background)
CUDA_VISIBLE_DEVICES=0 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_p1.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/gpu0/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/p1.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev &

# GPU 1 (foreground)
CUDA_VISIBLE_DEVICES=1 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_p2.json \
  --db_root_path /kaggle/working/dev_databases/ \
  --data_output_path /kaggle/working/results/gpu1/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/p2.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev

wait

# ===== MERGE =====
python << 'EOF'
import json
with open('/kaggle/working/results/gpu0/predict_dev.json') as f:
    r1 = json.load(f)
with open('/kaggle/working/results/gpu1/predict_dev.json') as f:
    r2 = json.load(f)
merged = {**{int(k): v for k, v in r1.items()},
          **{int(k) + len(r1): v for k, v in r2.items()}}
with open('/kaggle/working/results/predict_dev.json', 'w') as f:
    json.dump(merged, f, indent=4)
print(f"✅ Merged {len(merged)} predictions")
EOF
```

**Result:** Complete BIRD dev set in ~60-90 minutes using both T4 GPUs!

---

## Using Google Drive for Persistent Storage (Recommended)

### Why Use Google Drive in Kaggle?

✅ **Persistent across sessions** - Data survives even if Kaggle kernel crashes
✅ **Automatic sync** - Access files from Colab, local machine, or web
✅ **No manual download/upload** - Seamless workflow
✅ **Large storage** - 15 GB free (vs Kaggle's 20 GB temporary)
✅ **One-time data copy** - Upload zip to Kaggle, copy unzipped data to Drive once, reuse forever

### Setup: Mount Google Drive in Kaggle

Kaggle supports Google Drive mounting just like Colab!

#### Step 1: Enable Google Drive Access

In your Kaggle notebook:

```python
# Install Google Drive connector
!pip install -q pydrive

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')
```

**Note:** You'll be prompted to authenticate with your Google account. Follow the link and enter the authorization code.

#### Alternative Method (Direct OAuth)

```python
# Using gdown for simpler setup
!pip install -q gdown

# Or use kaggle's built-in Google Cloud Storage
from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()
```

### Complete Workflow with Google Drive

#### Initial Setup Cell

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -q transformers torch tqdm func_timeout

# Clone repository to Kaggle working directory
%cd /kaggle/working
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd DAMO-ConvAI/bird/llm

# Create directories in Google Drive
!mkdir -p /content/drive/MyDrive/bird_kaggle/checkpoints
!mkdir -p /content/drive/MyDrive/bird_kaggle/results

# Unzip BIRD data first
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/

# Copy BIRD data to Google Drive (if not already there)
# First time only:
!cp -r /kaggle/working/dev.json /content/drive/MyDrive/bird_kaggle/
!cp -r /kaggle/working/dev_databases/ /content/drive/MyDrive/bird_kaggle/
!cp -r /kaggle/working/dev_gold.sql /content/drive/MyDrive/bird_kaggle/

# Verify
!ls /content/drive/MyDrive/bird_kaggle/
```

#### Run Experiment with Google Drive Persistence

```python
# All data, checkpoints, and results stored in Google Drive
!python src/local_llm_request.py \
  --eval_path /content/drive/MyDrive/bird_kaggle/dev.json \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_kaggle/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --device cuda \
  --checkpoint_path /content/drive/MyDrive/bird_kaggle/checkpoints/smollm3_run1.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

**Benefits:**
- ✅ Checkpoint survives kernel crashes
- ✅ Results immediately available in Drive
- ✅ Can resume from any device (Kaggle, Colab, local)
- ✅ No need to download from Kaggle outputs

#### Run Evaluation with Google Drive

```python
# Evaluate predictions directly from Google Drive
!python src/evaluation.py \
  --predicted_sql_path /content/drive/MyDrive/bird_kaggle/results/ \
  --ground_truth_path /content/drive/MyDrive/bird_kaggle/ \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --diff_json_path /content/drive/MyDrive/bird_kaggle/dev.json \
  --data_mode dev \
  --num_cpus 4 \
  --meta_time_out 30.0
```

**Output Example:**
```
                     simple               moderate             challenging          total               
count                128                  425                  981                  1534                
======================================    ACCURACY    =====================================
accuracy             45.31                38.12                32.52                35.14               
===========================================================================================
Finished evaluation
```

### Resume from Another Session

If your Kaggle session ends, just start a new notebook and:

```python
# 1. Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Setup repo
%cd /kaggle/working
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd DAMO-ConvAI/bird/llm
!pip install -q transformers torch tqdm

# 3. Check progress
import json
checkpoint = json.load(open('/content/drive/MyDrive/bird_kaggle/checkpoints/smollm3_run1.json'))
print(f"Resume from: {checkpoint['total_completed']}/1534 questions")

# 4. Resume (same command as before)
!python src/local_llm_request.py \
  --eval_path /content/drive/MyDrive/bird_kaggle/dev.json \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_kaggle/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/bird_kaggle/checkpoints/smollm3_run1.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

### Complete End-to-End Notebook Template

```python
# ============================================================
# CELL 1: Setup - Run Once
# ============================================================

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -q transformers torch tqdm func_timeout

# Clone repo
%cd /kaggle/working
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd DAMO-ConvAI/bird/llm

# Create Google Drive directories
!mkdir -p /content/drive/MyDrive/bird_kaggle/{checkpoints,results,dev_databases}

# Unzip BIRD data
!unzip -q /kaggle/input/bird-dev-data/dev.zip -d /kaggle/working/

# Copy data to Google Drive (first time only)
# If you already have data in Drive, skip this
!cp /kaggle/working/dev.json /content/drive/MyDrive/bird_kaggle/
!cp /kaggle/working/dev_gold.sql /content/drive/MyDrive/bird_kaggle/
!cp -r /kaggle/working/dev_databases/* /content/drive/MyDrive/bird_kaggle/dev_databases/

print("✅ Setup complete!")
```

```python
# ============================================================
# CELL 2: Run Experiment - Can Re-run to Resume
# ============================================================

!python src/local_llm_request.py \
  --eval_path /content/drive/MyDrive/bird_kaggle/dev.json \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_kaggle/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/bird_kaggle/checkpoints/smollm3_run1.json \
  --checkpoint_interval 100 \
  --use_chat_template \
  --mode dev
```

```python
# ============================================================
# CELL 3: Monitor Progress - Run Anytime
# ============================================================

import json
import os

checkpoint_path = '/content/drive/MyDrive/bird_kaggle/checkpoints/smollm3_run1.json'

if os.path.exists(checkpoint_path):
    with open(checkpoint_path, 'r') as f:
        checkpoint = json.load(f)
    
    total = checkpoint['total_completed']
    percent = (total / 1534) * 100
    remaining = 1534 - total
    est_minutes = (remaining * 7) / 60
    
    print(f"📊 Progress: {total}/1534 questions ({percent:.1f}%)")
    print(f"✅ Last completed: Question {checkpoint['last_completed_idx']}")
    print(f"⏱️  Est. remaining: {est_minutes:.1f} minutes")
    
    # Show a sample prediction
    if '0' in checkpoint['results']:
        sample = checkpoint['results']['0']
        print(f"\n📝 Sample prediction:")
        print(sample[:150] + "...")
else:
    print("⏳ No checkpoint found yet - experiment not started")
```

```python
# ============================================================
# CELL 4: Run Evaluation - After Predictions Complete
# ============================================================

!python src/evaluation.py \
  --predicted_sql_path /content/drive/MyDrive/bird_kaggle/results/ \
  --ground_truth_path /content/drive/MyDrive/bird_kaggle/ \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --diff_json_path /content/drive/MyDrive/bird_kaggle/dev.json \
  --data_mode dev \
  --num_cpus 4 \
  --meta_time_out 30.0
```

```python
# ============================================================
# CELL 5: Download Results (Optional - Already in Drive!)
# ============================================================

# Results are already in Google Drive, but you can download locally if needed
from IPython.display import FileLink

# Create download link
result_file = '/content/drive/MyDrive/bird_kaggle/results/predict_dev.json'
!cp $result_file /kaggle/working/
FileLink('/kaggle/working/predict_dev.json')

print("📁 Results also available in Google Drive at:")
print("/content/drive/MyDrive/bird_kaggle/results/predict_dev.json")
```

### Dual GPU with Google Drive

```python
# ============================================================
# Run both GPUs with Google Drive persistence
# ============================================================

# Split dataset
import json
with open('/content/drive/MyDrive/bird_kaggle/dev.json', 'r') as f:
    data = json.load(f)
mid = len(data) // 2
with open('/kaggle/working/dev_p1.json', 'w') as f:
    json.dump(data[:mid], f)
with open('/kaggle/working/dev_p2.json', 'w') as f:
    json.dump(data[mid:], f)

# Create result directories
!mkdir -p /content/drive/MyDrive/bird_kaggle/results/{gpu0,gpu1}

# Run both GPUs
%%bash
cd /kaggle/working/DAMO-ConvAI/bird/llm

CUDA_VISIBLE_DEVICES=0 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_p1.json \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_kaggle/results/gpu0/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/bird_kaggle/checkpoints/part1.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev &

CUDA_VISIBLE_DEVICES=1 python src/local_llm_request.py \
  --eval_path /kaggle/working/dev_p2.json \
  --db_root_path /content/drive/MyDrive/bird_kaggle/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_kaggle/results/gpu1/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/bird_kaggle/checkpoints/part2.json \
  --checkpoint_interval 50 \
  --use_chat_template \
  --mode dev

wait

# Merge results
import json
with open('/content/drive/MyDrive/bird_kaggle/results/gpu0/predict_dev.json', 'r') as f:
    r1 = json.load(f)
with open('/content/drive/MyDrive/bird_kaggle/results/gpu1/predict_dev.json', 'r') as f:
    r2 = json.load(f)

merged = {}
for k, v in r1.items():
    merged[int(k)] = v
for k, v in r2.items():
    merged[int(k) + len(r1)] = v

with open('/content/drive/MyDrive/bird_kaggle/results/predict_dev.json', 'w') as f:
    json.dump(merged, f, indent=4)

print(f"✅ Merged {len(merged)} predictions → Google Drive")
```

### Troubleshooting Google Drive in Kaggle

#### "Module 'google.colab' not found"

Kaggle doesn't have `google.colab` by default. Use this instead:

```python
# Alternative: Use system mount
import os
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

# Or simpler: Just use kaggle's built-in persistence
# Upload your checkpoint to Kaggle Datasets
```

**Actually, for true Google Drive support:**

```python
# Install required packages
!pip install -q google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client

# Authenticate with Google Drive
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import pickle

SCOPES = ['https://www.googleapis.com/auth/drive.file']

# This will prompt for authentication
flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
creds = flow.run_local_server(port=0)

# Save credentials for next time
with open('token.pickle', 'wb') as token:
    pickle.dump(creds, token)
```

#### Simpler Alternative: Hybrid Approach

If Google Drive mounting is complex in Kaggle, use this hybrid strategy:

```python
# 1. Run experiment with local Kaggle checkpoints
!python src/local_llm_request.py \
  --eval_path /kaggle/input/bird-dev-data/dev.json \
  --db_root_path /kaggle/input/bird-dev-data/dev_databases/ \
  --data_output_path /kaggle/working/results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /kaggle/working/checkpoints/run.json \
  --checkpoint_interval 100 \
  --use_chat_template

# 2. At end of session: Upload to Google Drive via gdown or manual download
from google.colab import files
files.download('/kaggle/working/results/predict_dev.json')
files.download('/kaggle/working/checkpoints/run.json')

# 3. Next session: Upload checkpoint back
from google.colab import files
uploaded = files.upload()  # Upload your checkpoint.json
!mv *.json /kaggle/working/checkpoints/
```

### Best Practice: Use Kaggle Datasets for Persistence

The most reliable approach in Kaggle:

**First Run:**
1. Save everything to `/kaggle/working/`
2. Commit notebook → Outputs saved automatically
3. View outputs in "Output" tab

**Resume Run:**
1. Create new notebook
2. Add Data → Your Datasets → Add your previous notebook's output
3. Copy checkpoint: `!cp /kaggle/input/previous-run/checkpoint.json /kaggle/working/checkpoints/`
4. Re-run experiment

This is **more reliable than Google Drive mounting in Kaggle**.

### Recommendation

**For Kaggle:** Use native Kaggle output datasets (simpler, more reliable)
- Upload dev.zip as Kaggle dataset
- Unzip in notebook each session
- Save checkpoints/results to `/kaggle/working/` → commit outputs

**For Colab:** Use Google Drive mounting (works perfectly)
- Upload dev.zip once, unzip to Drive once
- All subsequent sessions use Drive directly

**For both:** The checkpoint system works identically - just adjust paths!

**Workflow Summary:**
1. **Upload:** dev.zip to Kaggle dataset (one-time, ~76 MB)
2. **Setup:** Each session: `unzip dev.zip` in notebook (~30 seconds)
3. **Run:** Use unzipped paths (`/kaggle/working/dev_databases/`)
4. **Persist:** Checkpoints via Kaggle outputs or Google Drive

---

## Summary: Best Setup for Each Platform

### Kaggle (Native Persistence)
```bash
# Data: /kaggle/input/your-dataset/
# Checkpoints: /kaggle/working/checkpoints/
# Results: /kaggle/working/results/
# Persist: Save notebook version → outputs saved
```

### Colab (Google Drive)
```bash
# Data: /content/drive/MyDrive/bird/data/
# Checkpoints: /content/drive/MyDrive/bird/checkpoints/
# Results: /content/drive/MyDrive/bird/results/
# Persist: Automatic via Google Drive
```

### Kaggle + Google Drive (Hybrid)
```bash
# Data: /kaggle/input/bird-data/
# Checkpoints: /kaggle/working/checkpoints/ (upload to Drive manually)
# Results: /kaggle/working/results/ (download from Drive)
# Persist: Manual sync or use datasets
```

---

Need help? Check the main checkpoint guide (`CHECKPOINT_GUIDE.md`) or open an issue on GitHub.

