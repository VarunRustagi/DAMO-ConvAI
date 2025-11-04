#!/usr/bin/env python3
"""
Quick test script to verify local LLM setup
Tests model loading and basic SQL generation
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

def test_model_loading(model_name="HuggingFaceTB/SmolLM3-3B"):
    """Test if model can be loaded"""
    print(f"🧪 Testing model: {model_name}")
    print("-" * 60)
    
    # Check CUDA
    if torch.cuda.is_available():
        print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        device = "cuda"
    else:
        print("⚠️  CUDA not available, using CPU")
        device = "cpu"
    
    print()
    
    # Load tokenizer
    print("Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("✅ Tokenizer loaded")
    except Exception as e:
        print(f"❌ Failed to load tokenizer: {e}")
        return False
    
    # Load model
    print("\nLoading model (this may take a minute)...")
    print("⚠️  Note: 3B model on CPU requires ~16GB RAM!")
    try:
        if device == "cuda":
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16
            ).to(device)
        else:
            # Use memory-efficient loading for CPU
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,  # Reduces memory usage
                torch_dtype=torch.float32
            )
        print("✅ Model loaded")
        print(f"   Device: {next(model.parameters()).device}")
        print(f"   Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Test generation
    print("\nTesting SQL generation...")
    print("⚠️  This may take 1-3 minutes on CPU...")
    test_prompt = """CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT,
    salary REAL,
    department TEXT
)

-- Using valid SQLite, answer the following questions for the tables provided above.
-- How many employees earn more than 50000?
SELECT """
    
    try:
        print("Tokenizing input...")
        inputs = tokenizer(test_prompt, return_tensors="pt").to(device)
        print("Generating SQL (this is slow on CPU)...")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,  # Reduced from 50 to save memory
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"✅ Generation successful!")
        print(f"\nGenerated SQL:")
        print(f"SELECT {generated[:100]}")
        
    except Exception as e:
        print(f"❌ Generation failed: {e}")
        print(f"   (This is expected if you have < 16GB RAM available)")
        return False
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)
    print("\n🚀 You're ready to run: sh ./run/run_smollm.sh")
    return True

if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM3-3B"
    
    print("=" * 60)
    print("Local LLM Setup Test")
    print("=" * 60)
    print()
    
    success = test_model_loading(model_name)
    sys.exit(0 if success else 1)

