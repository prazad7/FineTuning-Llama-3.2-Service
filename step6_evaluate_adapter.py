import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
ADAPTER_DIR = "./saved_lora_adapter"

print("--> Loading Base Model & Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

print(f"--> Attaching LoRA Adapter from '{ADAPTER_DIR}'...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
model.eval()

# Sample prompt matching your training dataset context
messages = [
    {"role": "system", "content": "You are a helpful automation assistant."},
    {"role": "user", "content": "How do I check GPU status in PyTorch?"}
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

print("--> Generating Model Response...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False                       # Deterministic output generation
    )

# Decode response starting right after the prompt tokens
response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

print("--> Step 6 Complete! Adapter evaluated successfully.\n")
print("--- Fine-Tuned Model Output ---")
print(response.strip())