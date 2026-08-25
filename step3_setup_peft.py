import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

# 1. Load 4-bit Base Model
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

# 2. Prepare Model for K-Bit (4-bit) Training
model = prepare_model_for_kbit_training(model)

# 3. Define LoRA / PEFT Configuration
peft_config = LoraConfig(
    r=16,                                    # Rank dimension
    lora_alpha=32,                           # Scaling factor
    target_modules=[                         # Layers to inject adapters into
        "q_proj", "v_proj"
    ],
    lora_dropout=0.05,                       # Dropout rate to prevent overfitting
    bias="none",                             # Do not train bias terms
    task_type="CAUSAL_LM"                    # Task type for text generation
)

# 4. Attach Adapters to Base Model
peft_model = get_peft_model(model, peft_config)

# 5. Print Parameter Breakdown
print("--> Step 3 Complete! LoRA configuration applied.")
print("\n--- Trainable Parameter Summary ---")
peft_model.print_trainable_parameters()