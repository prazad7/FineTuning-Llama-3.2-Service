Fine-Tuning Llama 3.2 (1B) & Local FastAPI Serving PipelineOverviewThis repository contains an end-to-end operational pipeline for fine-tuning Llama 3.2 (1B-Instruct) locally using QLoRA (Quantized Low-Rank Adaptation), fusing adapter deltas into base parameters, and hosting the unified model via a lightweight FastAPI inference microservice.

Designed for resource-constrained environments, this implementation optimizes VRAM consumption during training through 4-bit NormalFloat (NF4) quantization while ensuring zero-dependency serving at deployment.Technical Architecture & Pipeline Phases[ Raw Dataset ] ──> [ 

The pipeline executes through four sequential phases:
Phase 1: Quantized Supervised Fine-Tuning (SFT)Base Load: meta-llama/Llama-3.2-1B-Instruct loaded using bitsandbytes in 4-bit NF4 precision with bfloat16 compute data types, keeping baseline memory footprint under ~3 GB VRAM.Target Injections: Parameter-Efficient Fine-Tuning (peft) adapters configured at rank $r=32$ ($\alpha=64$) injected into linear target projections (q_proj, v_proj, k_proj, o_proj).Optimization: Fine-tuned via Hugging Face trl.SFTTrainer using Paged AdamW 8-bit optimization across chat-formatted completion targets.

Phase 2: Weight Merging & Artifact ExportUnquantized Base Loading: Base model re-instantiated in CPU RAM using 16-bit Floating Point (float16) precision.Parameter Fusion: Adapter weights mathematically merged directly into base tensors via .merge_and_unload().Artifact Serialization: Exported standalone, self-contained model binary directory and tokenizer configs, eliminating peft runtime overhead for inference.

Phase 3: REST API Service ImplementationMicroservice Layer: Built with FastAPI to expose synchronous inference endpoints (/generate).Validation & Schema: Request/Response payloads validated using pydantic schemas supporting multi-turn chat message structures.Prompt Structuring: Tokenized via model-native chat templates (tokenizer.apply_chat_template) targeting CUDA execution devices.

Phase 4: Endpoint Validation & VerificationLocal Hosting: Served locally using Uvicorn ASGI application server on 127.0.0.1:8000.Verification: Validated model adaptation against target dataset completions via PowerShell REST requests and interactive OpenAPI/Swagger interfaces (/docs).Directory StructurePlaintext.

Setup & Deployment GuidePrerequisitesOS: Windows 10/11 or LinuxGPU: NVIDIA GPU with CUDA 12.1+ supportPython: v3.10+Hugging Face Access: Authorized access token for Llama 3.2 models1. Environment ConfigurationPowerShell

# Create and activate virtual environment
python -m venv env
.\env\Scripts\Activate.ps1

# Install PyTorch CUDA dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install ML framework & serving suite
pip install transformers datasets peft trl bitsandbytes fastapi uvicorn pydantic

# Authenticate Hugging Face CLI
huggingface-cli login
2. Pipeline Execution SequenceStep A: Execute Fine-TuningTrain LoRA parameters against input datasets:PowerShellpython .\step4_force_memorization.py
Step B: Fuse Model WeightsMerge low-rank deltas into the unquantized base weights:PowerShellpython .\step7_merge_and_save.py
Step C: Serve Inference APIStart the local FastAPI server:PowerShelluvicorn step8_app:app --host 127.0.0.1 --port 8000
API Verification & UsageInteractive API DocumentationAccess the auto-generated Swagger UI at:[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)Sample Endpoint RequestPowerShellInvoke-RestMethod -Uri "http://127.0.0.1:8000/generate" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{
    "messages": [
      {"role": "system", "content": "You are a helpful automation assistant."},
      {"role": "user", "content": "What is QLoRA?"}
    ],
    "max_tokens": 150
  }'