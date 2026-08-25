Fine-Tuning Llama 3.2 (1B) & FastAPI Serving Pipeline
An end-to-end framework to fine-tune Llama 3.2 (1B-Instruct) locally using QLoRA (4-bit quantization + LoRA), merge adapter weights back into base parameters, and serve the final standalone model via a lightweight FastAPI REST endpoint.

🛠️ Requirements & Setup
Prerequisites
Windows / Linux with NVIDIA GPU (CUDA support)

Python 3.10+

Hugging Face Account (with access granted for meta-llama/Llama-3.2-1B-Instruct)

1. Virtual Environment Setup
PowerShell
python -m venv env
.\env\Scripts\Activate.ps1
2. Install Dependencies
PowerShell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft trl bitsandbytes fastapi uvicorn pydantic
3. Hugging Face Authentication
PowerShell
huggingface-cli login
🚀 Execution Steps
Step 1: Prepare Dataset (dataset.json)
Create dataset.json formatted with Llama 3.2 chat templates:

JSON
[
  {
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is QLoRA?"},
      {"role": "assistant", "content": "QLoRA combines 4-bit Quantization with Adapters to enable efficient fine-tuning on consumer GPUs."}
    ]
  }
]
Step 2: Train LoRA Adapters (train.py)
Run supervised fine-tuning using 4-bit NF4 quantization and target modules (q_proj, v_proj, k_proj, o_proj).

Python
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

formatted_texts = [{"text": tokenizer.apply_chat_template(sample["messages"], tokenize=False)} for sample in raw_data]
dataset = Dataset.from_list(formatted_texts)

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

print("--> Starting SFT Training...")
trainer.train()

OUTPUT_DIR = "./saved_lora_adapter"
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"--> Saved adapter to '{OUTPUT_DIR}'.")
Execute:

PowerShell
python train.py
Step 3: Merge Weights into Standalone Model (merge.py)
Fuse the output LoRA parameters back into the 16-bit base model to produce a deployment-ready model folder.

Python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
ADAPTER_DIR = "./saved_lora_adapter"
FINAL_SAVE_DIR = "./final_finetuned_model"

print("--> Loading Base Model in FP16 for weight merging...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu",
    trust_remote_code=True
)

print("--> Attaching and merging LoRA Adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
merged_model = model.merge_and_unload()

print(f"--> Saving final standalone model to '{FINAL_SAVE_DIR}'...")
merged_model.save_pretrained(FINAL_SAVE_DIR)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(FINAL_SAVE_DIR)

print("--> Merge complete!")
Execute:

PowerShell
python merge.py
Step 4: Serve Model via FastAPI (app.py)
Host the standalone model behind a local REST API.

Python
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

app = FastAPI(title="Fine-Tuned Llama 3.2 Service")
MODEL_DIR = "./final_finetuned_model"

print("--> Loading model for serving...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    quantization_config=bnb_config,
    device_map="auto"
)
model.eval()

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    max_tokens: Optional[int] = 150

@app.get("/")
def health_check():
    return {"status": "Model service running", "endpoint": "/generate"}

@app.post("/generate")
def generate_response(request: ChatRequest):
    try:
        formatted_messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        prompt = tokenizer.apply_chat_template(formatted_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=request.max_tokens, do_sample=False)
        
        response_text = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        return {"response": response_text.strip()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
🧪 Running & Testing the Service
1. Launch Server
PowerShell
uvicorn app:app --host 127.0.0.1 --port 8000
2. Test via PowerShell
PowerShell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/generate" -Method Post -ContentType "application/json" -Body '{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is QLoRA?"}]}'
3. Interactive Documentation
Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) in your browser to test endpoints via Swagger UI.