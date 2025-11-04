# Checkpoint Guide for Google Colab

## Overview

The checkpoint feature allows you to:
- 📁 **Save progress** every N questions (default: 10)
- 🔄 **Auto-resume** from where you left off if Colab disconnects
- ⏸️ **Pause and continue** anytime without losing work

## ⚠️ Important: Google Colab File Persistence

**Google Colab's runtime is temporary!** Files in `/content/` are deleted when:
- Runtime disconnects (12-hour limit on free tier)
- You close the browser
- Runtime crashes

### Solution: Mount Google Drive

All checkpoints should be saved to Google Drive for persistence.

## Setup in Google Colab

### Step 1: Mount Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2: Set Checkpoint Path

```bash
# Choose a path in your Google Drive
CHECKPOINT_PATH="/content/drive/MyDrive/bird_checkpoints/checkpoint_dev.json"
OUTPUT_PATH="/content/drive/MyDrive/bird_results/"
```

### Step 3: Run with Checkpointing

```bash
python local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path $OUTPUT_PATH \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --use_chat_template \
  --checkpoint_path $CHECKPOINT_PATH \
  --checkpoint_interval 100 \
  --mode dev
```

## Checkpoint File Structure

The checkpoint file (`checkpoint_dev.json`) contains:

```json
{
  "last_completed_idx": 99,
  "total_completed": 100,
  "results": {
    "0": "SELECT ... \t----- bird -----\tdb_name",
    "1": "SELECT ... \t----- bird -----\tdb_name",
    ...
  }
}
```

## Usage Examples

### Example 1: First Run (No Checkpoint)

```bash
python local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/checkpoints/run1.json \
  --checkpoint_interval 10 \
  --use_chat_template
```

**What happens:**
- 📂 No checkpoint found, starting from scratch
- 💾 Checkpoint saved: 10 questions completed (at question 10)
- 💾 Checkpoint saved: 20 questions completed (at question 20)
- ... continues until done or interrupted

### Example 2: Resume After Disconnect

**Same command as above** - just re-run it:

```bash
# Reconnect to Colab, remount Drive, then run the EXACT same command
python local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/checkpoints/run1.json \
  --checkpoint_interval 10 \
  --use_chat_template
```

**What happens:**
- 📂 Loaded checkpoint: 20 questions completed (up to index 19)
- Starting from question 20
- ⏭️ Skipping question 0 (already completed)
- ⏭️ Skipping question 1 (already completed)
- ... skips to question 20 and continues

### Example 3: Frequent Checkpointing (More Robust)

For longer runs, save more frequently:

```bash
python local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/checkpoints/run1.json \
  --checkpoint_interval 5 \  # Save every 5 questions instead of 10
  --use_chat_template
```

**Trade-off:**
- ✅ Less progress lost on disconnect
- ⚠️ Slightly slower (more I/O operations)

## Complete Colab Workflow

### Initial Setup Cell

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Clone repository
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd DAMO-ConvAI/bird/llm

# Install dependencies
!pip install torch transformers tqdm

# Download data (if not already in Drive)
!wget https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
!unzip dev.zip
```

### Run with Checkpointing Cell

```python
# Set paths
checkpoint_path = "/content/drive/MyDrive/bird_checkpoints/smollm3_dev.json"
output_path = "/content/drive/MyDrive/bird_results/"

# Run with checkpointing
!python src/local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path {output_path} \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path {checkpoint_path} \
  --checkpoint_interval 10 \
  --use_chat_template \
  --mode dev
```

### Check Progress Cell (Run Anytime)

```python
import json

checkpoint_path = "/content/drive/MyDrive/bird_checkpoints/smollm3_dev.json"

try:
    with open(checkpoint_path, 'r') as f:
        checkpoint = json.load(f)
    
    total = checkpoint['total_completed']
    last_idx = checkpoint['last_completed_idx']
    
    print(f"✅ Progress: {total} questions completed")
    print(f"📊 Last completed index: {last_idx}")
    print(f"⏱️ Estimated remaining: ~{(1534 - total) * 7 / 60:.1f} minutes")
except FileNotFoundError:
    print("❌ No checkpoint found yet")
```

## Where Are Checkpoints Saved?

### ❌ DON'T Save Here (Temporary)
```bash
--checkpoint_path /content/checkpoint.json          # Lost on disconnect!
--checkpoint_path /tmp/checkpoint.json              # Lost on disconnect!
--checkpoint_path ./checkpoint.json                 # Lost on disconnect!
```

### ✅ DO Save Here (Persistent)
```bash
--checkpoint_path /content/drive/MyDrive/bird_checkpoints/checkpoint.json  # ✅ Persists
--checkpoint_path /content/drive/MyDrive/checkpoints/run1.json             # ✅ Persists
```

## Accessing Checkpoints

### From Colab (After Disconnect)

1. Reconnect to Colab
2. Remount Google Drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Re-run the **same command** with the **same checkpoint_path**

### From Your Computer

1. Open Google Drive in browser
2. Navigate to the checkpoint folder
3. Download `checkpoint_dev.json`
4. View with any text editor or:
   ```python
   import json
   with open('checkpoint_dev.json') as f:
       data = json.load(f)
   print(f"Completed: {data['total_completed']} questions")
   ```

### From Another Colab Notebook

```python
from google.colab import drive
drive.mount('/content/drive')

import json

checkpoint_path = "/content/drive/MyDrive/bird_checkpoints/checkpoint_dev.json"
with open(checkpoint_path, 'r') as f:
    checkpoint = json.load(f)

print(f"Total completed: {checkpoint['total_completed']}")
print(f"Last index: {checkpoint['last_completed_idx']}")

# See first few results
for i in range(min(3, len(checkpoint['results']))):
    sql = checkpoint['results'][str(i)]
    print(f"\nQuestion {i}:")
    print(sql[:100] + "...")
```

## Troubleshooting

### "No checkpoint found" but I saved one!

**Cause:** Checkpoint not in Google Drive (saved to temporary `/content/` folder)

**Solution:** Make sure `--checkpoint_path` starts with `/content/drive/MyDrive/`

### Script crashes but checkpoint not saved

**Cause:** Checkpoint interval too large, crash happened before next save

**Solutions:**
- Use `--checkpoint_interval 5` (more frequent)
- Check the checkpoint file - it has the last completed index

### How to start fresh?

Delete or rename the checkpoint file:

```bash
# In Colab
!rm /content/drive/MyDrive/bird_checkpoints/checkpoint_dev.json

# Or rename it
!mv /content/drive/MyDrive/bird_checkpoints/checkpoint_dev.json \
   /content/drive/MyDrive/bird_checkpoints/checkpoint_dev_backup.json
```

### Multiple runs with different settings?

Use different checkpoint names:

```bash
--checkpoint_path /content/drive/MyDrive/checkpoints/smollm3_with_kg.json
--checkpoint_path /content/drive/MyDrive/checkpoints/smollm3_no_kg.json
--checkpoint_path /content/drive/MyDrive/checkpoints/llama_3B.json
```

## Performance Impact

- **Checkpoint interval 10:** ~0.1% overhead (recommended)
- **Checkpoint interval 5:** ~0.2% overhead (more robust)
- **Checkpoint interval 1:** ~1% overhead (very robust, slightly slower)

For a 3-hour run on T4, saving every 10 questions adds ~1-2 minutes total.

## Best Practices

1. ✅ **Always use Google Drive** for checkpoint paths
2. ✅ **Use descriptive names** (`smollm3_dev_kg.json` not `checkpoint.json`)
3. ✅ **Check progress** periodically with the progress checker cell
4. ✅ **Save checkpoints frequently** for long runs (interval 5-10)
5. ✅ **Keep the checkpoint file** until you verify the final results
6. ✅ **Back up successful runs** before deleting checkpoints

## Example: Complete Colab Notebook

```python
# ============= CELL 1: Setup =============
from google.colab import drive
drive.mount('/content/drive')

# Create checkpoint directory if it doesn't exist
!mkdir -p /content/drive/MyDrive/bird_checkpoints
!mkdir -p /content/drive/MyDrive/bird_results

%cd /content
!git clone https://github.com/AlibabaResearch/DAMO-ConvAI.git
%cd DAMO-ConvAI/bird/llm

# Install dependencies
!pip install -q torch transformers tqdm

# ============= CELL 2: Run Experiment =============
# This cell can be re-run anytime - it will auto-resume!
!python src/local_llm_request.py \
  --eval_path data/dev.json \
  --db_root_path data/dev_databases/ \
  --data_output_path /content/drive/MyDrive/bird_results/ \
  --model_name HuggingFaceTB/SmolLM3-3B \
  --checkpoint_path /content/drive/MyDrive/bird_checkpoints/smollm3_dev.json \
  --checkpoint_interval 10 \
  --use_chat_template \
  --mode dev

# ============= CELL 3: Check Progress =============
import json
checkpoint_path = "/content/drive/MyDrive/bird_checkpoints/smollm3_dev.json"

with open(checkpoint_path, 'r') as f:
    checkpoint = json.load(f)

print(f"✅ Completed: {checkpoint['total_completed']}/1534 questions")
print(f"📊 Progress: {checkpoint['total_completed']/1534*100:.1f}%")
```

---

**Pro Tip:** Colab Pro/Pro+ has longer runtime limits and faster GPUs (A100), making disconnections less likely!

