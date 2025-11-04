# Data Flow Comparison: T5 vs SmolLM3 (with/without LoRA)

## Current Setup: T5 (Encoder-Decoder)

### Input Processing
```python
# What the code creates
seq_in = "What is the highest rate? ; schema: | california_schools | frpm : ..."
seq_out = "california_schools | SELECT `Free Meal Count` / `Enrollment` FROM frpm ..."

# Tokenization (separate encoder/decoder)
encoder_input_ids = tokenizer(seq_in)  # [363, 19, 8, ...]
decoder_labels = tokenizer(seq_out)    # [3540, 1820, 1738, ...]

# Model input
item = {
    'input_ids': encoder_input_ids,     # Shape: [1024]
    'labels': decoder_labels,            # Shape: [128]
}
```

### Model Forward Pass
```python
# T5 architecture
loss = model(
    input_ids=input_ids,        # Encoder processes question + schema
    labels=labels,              # Decoder generates SQL
).loss

# Information flow:
# input_ids → Encoder → hidden_states → Decoder → SQL tokens
#                                          ↑
#                                        labels (target)
```

---

## Option 1: SmolLM3 + Full Fine-Tuning (No LoRA)

### Input Processing (CHANGED)
```python
# Need to concatenate everything
seq_in = "Question: What is the highest rate?\nSchema: | california_schools | frpm : ...\nSQL: "
seq_out = "SELECT `Free Meal Count` / `Enrollment` FROM frpm ..."

# Concatenate input + output
full_sequence = seq_in + seq_out

# Tokenization (single sequence)
input_ids = tokenizer(full_sequence).input_ids
# [363, 19, 8, ..., 1738, 3540, ...]
#  ^question/schema^  ^   SQL    ^

# Create labels with masking
question_schema_length = len(tokenizer(seq_in).input_ids)
labels = [-100] * question_schema_length + tokenizer(seq_out).input_ids
# [-100, -100, ..., 1738, 3540, ...]
#  ^ignore these^   ^compute loss^

# Model input
item = {
    'input_ids': input_ids,      # Shape: [1152] (1024+128)
    'labels': labels,             # Shape: [1152]
}
```

### Model Forward Pass (CHANGED)
```python
# SmolLM3 architecture (decoder-only)
loss = model(
    input_ids=input_ids,        # Decoder processes ENTIRE sequence
    attention_mask=attention_mask,
    labels=labels,              # Loss only computed on SQL portion (non -100)
).loss

# Information flow:
# input_ids → Decoder → logits (for all positions)
#                         ↓
#                    compute loss only where labels != -100
```

### Training (SAME as T5)
```python
# All parameters trainable
for param in model.parameters():
    param.requires_grad = True  # ✅ 1.7B parameters

# Standard training loop
optimizer = AdamW(model.parameters(), lr=5e-5)
for batch in dataloader:
    loss = model(**batch).loss
    loss.backward()
    optimizer.step()
```

---

## Option 2: SmolLM3 + LoRA Fine-Tuning

### Input Processing (SAME as SmolLM3 full FT)
```python
# Exactly the same as Option 1
seq_in = "Question: What is the highest rate?\nSchema: | california_schools | frpm : ...\nSQL: "
seq_out = "SELECT `Free Meal Count` / `Enrollment` FROM frpm ..."
full_sequence = seq_in + seq_out

input_ids = tokenizer(full_sequence).input_ids
labels = [-100] * len(tokenizer(seq_in).input_ids) + tokenizer(seq_out).input_ids

item = {
    'input_ids': input_ids,
    'labels': labels,
}
```

### Model Setup (ONLY DIFFERENCE)
```python
from peft import LoraConfig, get_peft_model

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM3-3B")

# Apply LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.1,
)
model = get_peft_model(base_model, lora_config)

# Now only LoRA parameters are trainable
model.print_trainable_parameters()
# trainable params: 8,388,608 || all params: 1,708,388,608 || trainable%: 0.49%
```

### Model Forward Pass (SAME as full FT)
```python
# Forward pass is IDENTICAL to full fine-tuning
loss = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels,
).loss

# Internally, LoRA does:
# attention_output = (W_original + LoRA_A @ LoRA_B) @ x
#                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#                     Combined transformation

# But from outside, it looks the same!
```

### Training (ONLY DIFFERENCE: which params update)
```python
# Only LoRA adapters are trainable
# Base model (1.7B params) is frozen ❄️
# LoRA (8M params) is trainable 🔥

optimizer = AdamW(model.parameters(), lr=5e-5)  # Only updates LoRA params
for batch in dataloader:
    loss = model(**batch).loss
    loss.backward()  # Gradients only for LoRA params
    optimizer.step()  # Updates only LoRA weights
```

---

## Summary Table

| Aspect | T5 (Current) | SmolLM3 Full FT | SmolLM3 + LoRA |
|--------|-------------|-----------------|----------------|
| **Architecture** | Encoder-Decoder | Decoder-Only | Decoder-Only |
| **Input Format** | Question + Schema (encoder) | Question + Schema + SQL | Question + Schema + SQL |
| **Label Format** | SQL only | Masked Question/Schema + SQL | Masked Question/Schema + SQL |
| **Sequence Length** | Input: 1024, Output: 128 | Combined: 1152 | Combined: 1152 |
| **Forward Pass** | Separate encoder/decoder | Single decoder | Single decoder |
| **What Model Sees** | ✅ Different | ✅ Same | ✅ **SAME** |
| **Trainable Params** | 100% (~3B) | 100% (~1.7B) | ~0.5% (~8M) |
| **Memory Usage** | High | High | **Low** |
| **Training Speed** | Slow | Slow | **Fast** |

---

## Key Insights

1. **LoRA doesn't change data format** - It's just a parameter-efficient training method
2. **Decoder-only architecture changes data format** - Must concatenate input + output
3. **SmolLM3 with LoRA sees exactly the same data as without LoRA**
4. **The only difference with LoRA is which parameters get updated during training**

---

## Code Changes Required

### For T5 → SmolLM3 (with or without LoRA):

1. ✅ Change input format (concatenate question + schema + SQL)
2. ✅ Change label masking (mask question/schema portion)
3. ✅ Change model architecture (encoder-decoder → decoder-only)
4. ✅ Adjust tokenization (single sequence instead of separate)

### For Full FT → LoRA (same architecture):

1. ✅ Add PEFT library
2. ✅ Apply LoRA config to model
3. ❌ **NO CHANGE** to data processing
4. ❌ **NO CHANGE** to forward pass
5. ❌ **NO CHANGE** to input/output format

---

## Practical Example

```python
# Data processing is IDENTICAL for both

# 1. Create input
question = "What is the highest rate?"
schema = "| california_schools | frpm : free_meal_count, enrollment"
sql = "SELECT free_meal_count / enrollment FROM frpm ORDER BY ... LIMIT 1"

full_text = f"Question: {question}\nSchema: {schema}\nSQL: {sql}"

# 2. Tokenize
tokens = tokenizer(full_text, return_tensors="pt")
input_ids = tokens.input_ids

# 3. Create labels
prompt_length = len(tokenizer(f"Question: {question}\nSchema: {schema}\nSQL: ").input_ids)
labels = input_ids.clone()
labels[0, :prompt_length] = -100  # Mask everything before SQL

# 4. Forward pass - SAME for both!
loss_full_ft = full_ft_model(input_ids=input_ids, labels=labels).loss
loss_lora = lora_model(input_ids=input_ids, labels=labels).loss

# Both see the same input_ids and labels!
# Only difference is which weights get updated during backward pass
```

