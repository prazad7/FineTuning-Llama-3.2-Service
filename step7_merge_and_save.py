import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
ADAPTER_DIR = "./saved_lora_adapter"
FINAL_SAVE_DIR = "./final_finetuned_model"

print("--> Loading Base Model in FP16 for weight merging...")
# Load base model into RAM/CPU or GPU in 16-bit float
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",                          # Load on CPU RAM to avoid GPU VRAM memory spikes during merge
    trust_remote_code=True
)

print(f"--> Attaching LoRA Adapter from '{ADAPTER_DIR}'...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

print("--> Merging LoRA adapter weights into base model parameters...")
# Fuse adapter weights directly into base model
merged_model = model.merge_and_unload()

print(f"--> Saving final merged standalone model to '{FINAL_SAVE_DIR}'...")
merged_model.save_pretrained(FINAL_SAVE_DIR)

# Save tokenizer alongside final weights
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(FINAL_SAVE_DIR)

print(f"--> Step 7 Complete! Standalone fine-tuned model saved in '{FINAL_SAVE_DIR}'.")