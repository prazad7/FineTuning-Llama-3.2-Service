import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# Target the official Instruct model for Chat SFT
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct" 

print("--> Configuring 4-bit QLoRA Quantization...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

print(f"--> Loading Tokenizer for {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"--> Loading Quantized Model into GPU VRAM...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

vram_used = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"--> Step 1 Complete! Model loaded.")
print(f"--> VRAM Allocated for Base Model: {vram_used:.2f} GB")