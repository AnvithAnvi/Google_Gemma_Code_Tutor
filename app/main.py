# app/main.py

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "google/gemma-2-2b-it"
ADAPTER_DIR = "outputs/gemma-code-tutor-qlora"

app = FastAPI(title="Gemma 2 Code Tutor API")

# Mount static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

# -----------------------
# Model loading
# -----------------------

model = None
tokenizer = None
device = None

def load_model():
    global model, tokenizer, device
    
    # Check if adapter exists
    adapter_files = ["adapter_config.json", "adapter_model.safetensors"]
    if not all(os.path.exists(os.path.join(ADAPTER_DIR, f)) for f in adapter_files):
        print(f"⚠️  Warning: Trained model not found in {ADAPTER_DIR}")
        print("Please run training first: python training/train_gemma_qlora.py")
        return False
    
    print("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load base model on CPU/MPS (no bitsandbytes on Mac)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device.type == "mps" else torch.float32,
    )
    base_model.to(device)
    
    print("Loading LoRA adapters...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.to(device)
    model.eval()
    
    print("✅ Model loaded successfully!")
    return True

# Try to load model on startup
load_model()

# -----------------------
# Request/response models
# -----------------------

class AskRequest(BaseModel):
    question: str
    code: Optional[str] = ""
    max_new_tokens: int = 256
    temperature: float = 0.2
    top_p: float = 0.9

class AskResponse(BaseModel):
    answer: str


# -----------------------
# Helper
# -----------------------

def generate_answer(question: str, code: str = "",
                    max_new_tokens: int = 256,
                    temperature: float = 0.2,
                    top_p: float = 0.9) -> str:
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python training/train_gemma_qlora.py"
        )
    
    # Enhanced prompt for better markdown formatting
    system_instruction = "You are a helpful coding tutor. Always format code using markdown code blocks with triple backticks (```). Use proper syntax highlighting by specifying the language (e.g., ```python). Format your explanations clearly with proper line breaks."
    
    user_content = question
    if code and code.strip():
        user_content += "\n\nCode:\n```\n" + code + "\n```"

    messages = [
        {"role": "user", "content": system_instruction + "\n\n" + user_content},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )

    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return answer.strip()


# -----------------------
# Routes
# -----------------------

@app.get("/")
def root():
    return FileResponse("app/static/index.html")

@app.get("/api/status")
def status():
    model_status = "ready" if model is not None else "not trained"
    return {
        "message": "Gemma 2 Code Tutor is alive 🧠",
        "status": model_status,
        "info": "Train the model first if status is 'not trained': python training/train_gemma_qlora.py"
    }

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    answer = generate_answer(
        req.question,
        req.code or "",
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
    )
    return AskResponse(answer=answer)
