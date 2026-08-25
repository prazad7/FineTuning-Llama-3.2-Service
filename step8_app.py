import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

app = FastAPI(title="Fine-Tuned Llama 3.2 Service")

MODEL_DIR = "./final_finetuned_model"

print("--> Loading fine-tuned model into VRAM for API serving...")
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
print("--> Model loaded! FastAPI service ready.")

# Define Request Schema
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    max_tokens: Optional[int] = 150

@app.post("/generate")
def generate_response(request: ChatRequest):
    try:
        # Format payload into chat template
        formatted_messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
        prompt = tokenizer.apply_chat_template(formatted_messages, tokenize=False, add_generation_prompt=True)
        
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                do_sample=False
            )
        
        response_text = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:], 
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )
        
        return {"response": response_text.strip()}
    
    except Exception as e:
        raise HTTPException(status_status=500, detail=str(e))

@app.get("/")
def home():
    return {"status": "Model API is running", "endpoint": "/generate"}        