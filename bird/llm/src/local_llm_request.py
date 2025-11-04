#!/usr/bin/env python3
"""
Local LLM Request Script for BIRD Benchmark
Supports: SmolLM3, Llama, Mistral, and other HuggingFace models
"""

import argparse
import json
import os
import re
import sqlite3
from typing import Dict, List, Optional, Tuple
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# ============================================================================
# REUSED FUNCTIONS FROM gpt_request.py (Model-Agnostic)
# ============================================================================

def new_directory(path):  
    if not os.path.exists(path):  
        os.makedirs(path)

def nice_look_table(column_names: list, values: list):
    """Format table data nicely for prompt"""
    rows = []
    widths = [max(len(str(value[i])) for value in values + [column_names]) for i in range(len(column_names))]
    header = ''.join(f'{column.rjust(width)} ' for column, width in zip(column_names, widths))
    for value in values:
        row = ''.join(f'{str(v).rjust(width)} ' for v, width in zip(value, widths))
        rows.append(row)
    rows = "\n".join(rows)
    final_output = header + '\n' + rows
    return final_output

def generate_schema_prompt(db_path: str, num_rows: Optional[int] = None) -> str:
    """
    Extract CREATE TABLE statements and optionally sample rows from database
    
    Args:
        db_path: Path to SQLite database
        num_rows: Number of sample rows to include (None = no samples)
    
    Returns:
        Formatted schema prompt string
    """
    full_schema_prompt_list = []
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = cursor.fetchall()
    schemas = {}
    
    for table in tables:
        if table[0] == 'sqlite_sequence':
            continue
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='{}';".format(table[0]))
        create_prompt = cursor.fetchone()[0]
        schemas[table[0]] = create_prompt
        
        if num_rows:
            cur_table = table[0]
            if cur_table in ['order', 'by', 'group']:
                cur_table = "`{}`".format(cur_table)
            
            try:
                cursor.execute("SELECT * FROM {} LIMIT {}".format(cur_table, num_rows))
                column_names = [description[0] for description in cursor.description]
                values = cursor.fetchall()
                rows_prompt = nice_look_table(column_names=column_names, values=values)
                verbose_prompt = "/* \n {} example rows: \n SELECT * FROM {} LIMIT {}; \n {} \n */".format(
                    num_rows, cur_table, num_rows, rows_prompt)
                schemas[table[0]] = "{} \n {}".format(create_prompt, verbose_prompt)
            except Exception as e:
                print(f"Warning: Could not fetch sample rows from {cur_table}: {e}")
    
    for k, v in schemas.items():
        full_schema_prompt_list.append(v)
    
    schema_prompt = "\n\n".join(full_schema_prompt_list)
    conn.close()
    return schema_prompt

def generate_comment_prompt(question: str, knowledge: Optional[str] = None) -> str:
    """Generate the question prompt with optional external knowledge"""
    pattern_prompt_no_kg = "-- Using valid SQLite, answer the following questions for the tables provided above."
    pattern_prompt_kg = "-- Using valid SQLite and understanding External Knowledge, answer the following questions for the tables provided above."
    question_prompt = "-- {}".format(question)
    
    if knowledge:
        knowledge_prompt = "-- External Knowledge: {}".format(knowledge)
        result_prompt = knowledge_prompt + '\n' + pattern_prompt_kg + '\n' + question_prompt
    else:
        result_prompt = pattern_prompt_no_kg + '\n' + question_prompt
    
    return result_prompt

def generate_combined_prompts_one(db_path: str, question: str, knowledge: Optional[str] = None, num_rows: int = 3) -> str:
    """
    Combine schema and question into a complete prompt
    
    Args:
        db_path: Path to SQLite database
        question: Natural language question
        knowledge: Optional external knowledge
        num_rows: Number of sample rows to include in schema
    
    Returns:
        Complete prompt string ready for LLM
    """
    schema_prompt = generate_schema_prompt(db_path, num_rows=num_rows)
    comment_prompt = generate_comment_prompt(question, knowledge)
    combined_prompt = schema_prompt + '\n\n' + comment_prompt + '\nSELECT '
    return combined_prompt

def decouple_question_schema(datasets: List[Dict], db_root_path: str) -> Tuple[List[str], List[str], List[str]]:
    """Parse dev.json into separate lists"""
    question_list = []
    db_path_list = []
    knowledge_list = []
    
    for data in datasets:
        question_list.append(data['question'])
        cur_db_path = db_root_path + data['db_id'] + '/' + data['db_id'] + '.sqlite'
        db_path_list.append(cur_db_path)
        knowledge_list.append(data.get('evidence', ''))
    
    return question_list, db_path_list, knowledge_list

def generate_sql_file(sql_lst: List[str], output_path: Optional[str] = None) -> Dict:
    """Save SQL predictions in required format"""
    result = {}
    for i, sql in enumerate(sql_lst):
        result[i] = sql
    
    if output_path:
        directory_path = os.path.dirname(output_path)
        new_directory(directory_path)
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=4)
    
    return result

def load_checkpoint(checkpoint_path: str) -> Tuple[Dict[int, str], int]:
    """
    Load checkpoint file to resume processing
    
    Returns:
        completed_results: Dict mapping question index to SQL result
        last_completed_idx: Index of last completed question
    """
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            checkpoint_data = json.load(f)
        completed_results = {int(k): v for k, v in checkpoint_data.get('results', {}).items()}
        last_idx = checkpoint_data.get('last_completed_idx', -1)
        print(f"📂 Loaded checkpoint: {len(completed_results)} questions completed (up to index {last_idx})")
        return completed_results, last_idx
    else:
        print("📂 No checkpoint found, starting from scratch")
        return {}, -1

def save_checkpoint(checkpoint_path: str, results: Dict[int, str], last_idx: int):
    """Save checkpoint with current progress"""
    checkpoint_data = {
        'last_completed_idx': last_idx,
        'total_completed': len(results),
        'results': results
    }
    directory_path = os.path.dirname(checkpoint_path)
    new_directory(directory_path)
    with open(checkpoint_path, 'w') as f:
        json.dump(checkpoint_data, f, indent=4)
    print(f"💾 Checkpoint saved: {len(results)} questions completed")

# ============================================================================
# NEW FUNCTIONS FOR LOCAL LLM INFERENCE
# ============================================================================

def extract_sql_from_response(response: str) -> str:
    """
    Extract SQL query from model response which may contain extra text
    
    Handles cases like:
    - "Here's the SQL: SELECT ..."
    - "```sql\nSELECT ...\n```"
    - Extra explanations after query
    """
    # Remove markdown code blocks
    response = re.sub(r'```sql\s*', '', response)
    response = re.sub(r'```\s*', '', response)
    
    # Try to find SQL starting with SELECT
    sql_match = re.search(r'(SELECT\s+.+?)(?:\n\n|;|\Z)', response, re.IGNORECASE | re.DOTALL)
    if sql_match:
        sql = sql_match.group(1).strip()
        # Remove trailing semicolon if present
        sql = sql.rstrip(';').strip()
        return sql
    
    # If no SELECT found, try to clean up the response
    response = response.strip()
    if response.upper().startswith('SELECT'):
        # Remove everything after semicolon or double newline
        sql = re.split(r';|\n\n', response)[0].strip()
        return sql
    
    # Last resort: return cleaned response
    return response.strip()

def load_model_and_tokenizer(model_name: str, device: str = "cuda", load_in_8bit: bool = False):
    """
    Load HuggingFace model and tokenizer
    
    Args:
        model_name: HuggingFace model identifier
        device: "cuda" or "cpu"
        load_in_8bit: Use 8-bit quantization to save memory
    
    Returns:
        model, tokenizer
    """
    print(f"Loading model: {model_name}")
    print(f"Device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with optional quantization
    if load_in_8bit and device == "cuda":
        print("Loading in 8-bit mode to save memory...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            load_in_8bit=True,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
    
    model.eval()
    print(f"Model loaded successfully!")
    print(f"Model device: {next(model.parameters()).device}")
    
    return model, tokenizer

def generate_sql_with_local_llm(
    prompt: str,
    model,
    tokenizer,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    use_chat_template: bool = True
) -> str:
    """
    Generate SQL using local LLM
    
    Args:
        prompt: Complete prompt with schema + question
        model: Loaded model
        tokenizer: Loaded tokenizer
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 = greedy)
        use_chat_template: Whether to use chat template formatting
    
    Returns:
        Generated SQL string
    """
    try:
        # Format prompt based on model type
        if use_chat_template and hasattr(tokenizer, 'apply_chat_template'):
            messages = [
                {"role": "system", "content": "You are an expert SQL generator. Generate only valid SQLite queries without explanations."},
                {"role": "user", "content": prompt}
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            # For non-chat models, use raw prompt
            formatted_prompt = prompt
        
        # Tokenize
        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096  # Adjust based on model's max context
        ).to(model.device)
        
        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 1.0,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                # Stop tokens for SQL
                # Note: stopping_criteria could be added here for better control
            )
        
        # Decode output (excluding input prompt)
        generated_ids = outputs[0][inputs.input_ids.shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Extract SQL from response
        sql = extract_sql_from_response(generated_text)
        
        return sql
        
    except Exception as e:
        print(f"Error during generation: {e}")
        return "SELECT 1"  # Fallback query

def collect_response_from_local_llm(
    db_path_list: List[str],
    question_list: List[str],
    model,
    tokenizer,
    knowledge_list: Optional[List[str]] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    num_sample_rows: int = 3,
    use_chat_template: bool = True,
    checkpoint_path: Optional[str] = None,
    checkpoint_interval: int = 100
) -> List[str]:
    """
    Generate SQL predictions for all questions using local LLM with checkpointing
    
    Args:
        db_path_list: List of database paths
        question_list: List of questions
        model: Loaded model
        tokenizer: Loaded tokenizer
        knowledge_list: Optional list of external knowledge
        max_new_tokens: Max tokens to generate per query
        temperature: Sampling temperature
        num_sample_rows: Number of sample rows in schema
        use_chat_template: Use chat template formatting
        checkpoint_path: Path to save checkpoints (None = no checkpointing)
        checkpoint_interval: Save checkpoint every N questions
    
    Returns:
        List of formatted SQL strings: "SQL\t----- bird -----\tdb_name"
    """
    # Load checkpoint if exists
    completed_results = {}
    start_idx = 0
    if checkpoint_path:
        completed_results, last_completed = load_checkpoint(checkpoint_path)
        start_idx = last_completed + 1
    
    print(f"\nGenerating predictions for {len(question_list)} questions...")
    print(f"Temperature: {temperature}, Max tokens: {max_new_tokens}")
    if checkpoint_path:
        print(f"Checkpointing enabled: saving every {checkpoint_interval} questions")
        print(f"Starting from question {start_idx}")
    
    for i, question in tqdm(enumerate(question_list), total=len(question_list)):
        # Skip already completed questions
        if i in completed_results:
            print(f'⏭️  Skipping question {i} (already completed)')
            continue
            
        print(f'\n--------------------- Processing {i}th question ---------------------')
        print(f'Question: {question}')
        
        # Build prompt
        knowledge = knowledge_list[i] if knowledge_list else None
        try:
            cur_prompt = generate_combined_prompts_one(
                db_path=db_path_list[i],
                question=question,
                knowledge=knowledge,
                num_rows=num_sample_rows
            )
            
            # Generate SQL
            sql = generate_sql_with_local_llm(
                prompt=cur_prompt,
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                use_chat_template=use_chat_template
            )
            
            # Ensure SQL starts with SELECT
            if not sql.strip().upper().startswith('SELECT'):
                sql = 'SELECT ' + sql
            
            print(f'Generated SQL: {sql[:100]}...')
            
        except Exception as e:
            print(f'Error processing question {i}: {e}')
            sql = 'SELECT 1'  # Fallback
        
        # Format output: "SQL\t----- bird -----\tdb_name"
        db_id = db_path_list[i].split('/')[-1].split('.sqlite')[0]
        formatted_sql = sql + '\t----- bird -----\t' + db_id
        completed_results[i] = formatted_sql
        
        # Save checkpoint periodically
        if checkpoint_path and (i + 1) % checkpoint_interval == 0:
            save_checkpoint(checkpoint_path, completed_results, i)
    
    # Final checkpoint save
    if checkpoint_path:
        save_checkpoint(checkpoint_path, completed_results, len(question_list) - 1)
    
    # Convert dict to list (maintaining order)
    response_list = [completed_results[i] for i in range(len(question_list))]
    return response_list

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Generate SQL using local LLMs for BIRD benchmark')
    
    # Data arguments
    parser.add_argument('--eval_path', type=str, required=True, help='Path to dev.json or test.json')
    parser.add_argument('--db_root_path', type=str, required=True, help='Root path to database folders')
    parser.add_argument('--data_output_path', type=str, required=True, help='Output directory for predictions')
    parser.add_argument('--mode', type=str, default='dev', choices=['dev', 'test'], help='Evaluation mode')
    
    # Model arguments
    parser.add_argument('--model_name', type=str, default='HuggingFaceTB/SmolLM3-3B', 
                       help='HuggingFace model name')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                       help='Device to run model on')
    parser.add_argument('--load_in_8bit', action='store_true',
                       help='Load model in 8-bit mode to save memory')
    
    # Generation arguments
    parser.add_argument('--max_new_tokens', type=int, default=512,
                       help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.0,
                       help='Sampling temperature (0 = greedy)')
    parser.add_argument('--num_sample_rows', type=int, default=3,
                       help='Number of sample rows to include in schema')
    parser.add_argument('--use_chat_template', action='store_true',
                       help='Use chat template formatting (recommended for chat models)')
    
    # Optional arguments
    parser.add_argument('--use_knowledge', type=str, default='False', choices=['True', 'False'],
                       help='Include external knowledge in prompts')
    parser.add_argument('--debug', action='store_true',
                       help='Run on first 3 examples only for debugging')
    
    # Checkpoint arguments
    parser.add_argument('--checkpoint_path', type=str, default=None,
                       help='Path to save/load checkpoints (enables auto-resume)')
    parser.add_argument('--checkpoint_interval', type=int, default=10,
                       help='Save checkpoint every N questions (default: 10)')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        args.device = 'cpu'
    
    # Load data
    print(f"\nLoading data from {args.eval_path}...")
    eval_data = json.load(open(args.eval_path, 'r'))
    
    # Debug mode
    if args.debug:
        print("DEBUG MODE: Processing only first 3 examples")
        eval_data = eval_data[:3]
    
    # Parse data
    question_list, db_path_list, knowledge_list = decouple_question_schema(
        datasets=eval_data,
        db_root_path=args.db_root_path
    )
    
    print(f"Loaded {len(question_list)} questions")
    assert len(question_list) == len(db_path_list) == len(knowledge_list)
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name,
        device=args.device,
        load_in_8bit=args.load_in_8bit
    )
    
    # Generate predictions
    if args.use_knowledge == 'True':
        print("\n==> Using external knowledge")
        responses = collect_response_from_local_llm(
            db_path_list=db_path_list,
            question_list=question_list,
            model=model,
            tokenizer=tokenizer,
            knowledge_list=knowledge_list,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            num_sample_rows=args.num_sample_rows,
            use_chat_template=args.use_chat_template,
            checkpoint_path=args.checkpoint_path,
            checkpoint_interval=args.checkpoint_interval
        )
    else:
        print("\n==> NOT using external knowledge")
        responses = collect_response_from_local_llm(
            db_path_list=db_path_list,
            question_list=question_list,
            model=model,
            tokenizer=tokenizer,
            knowledge_list=None,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            num_sample_rows=args.num_sample_rows,
            use_chat_template=args.use_chat_template,
            checkpoint_path=args.checkpoint_path,
            checkpoint_interval=args.checkpoint_interval
        )
    
    # Save results
    output_name = args.data_output_path + f'predict_{args.mode}.json'
    generate_sql_file(sql_lst=responses, output_path=output_name)
    
    print(f'\n✅ Successfully generated predictions for {len(responses)} questions')
    print(f'Model: {args.model_name}')
    print(f'Output: {output_name}')
    print(f'Use knowledge: {args.use_knowledge}')

if __name__ == '__main__':
    main()

