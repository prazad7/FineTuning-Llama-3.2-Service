import torch
import json
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model = prepare_model_for_kbit_training(model)

# Higher capacity LoRA target configuration
peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM"
)

with open("dataset.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# Format dataset using official chat template
formatted_texts = []
for sample in raw_data:
    text = tokenizer.apply_chat_template(sample["messages"], tokenize=False)
    formatted_texts.append({"text": text})

dataset = Dataset.from_list(formatted_texts)

# SFTConfig configured for high epoch / fast convergence on small datasets
sft_config = SFTConfig(
    output_dir="./lora_outputs",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-3,
    logging_steps=1,
    num_train_epochs=40,
    dataset_text_field="text",
    max_length=512,
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=sft_config
)

print("--> Retraining with expanded modules and 40 epochs...")
trainer.train()

# Save updated adapter directly
OUTPUT_DIR = "./saved_lora_adapter"
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"--> Step Complete! Saved adapter to '{OUTPUT_DIR}'.")