import json
from datasets import Dataset
from transformers import AutoTokenizer

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Load JSON
with open("dataset.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# Convert to Hugging Face Dataset
dataset = Dataset.from_list(raw_data)

# Format single sample using Llama 3.2 Chat Template
formatted_sample = tokenizer.apply_chat_template(
    dataset[0]["messages"], 
    tokenize=False, 
    add_generation_prompt=False
)

print("--> Step 2 Complete! Dataset loaded and formatted successfully.")
print("\n--- Formatted Sample Preview ---")
print(formatted_sample)