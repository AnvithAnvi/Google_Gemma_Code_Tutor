# 🧠 Gemma Code Tutor

**A Fine-Tuned Large Language Model for Programming Education**

An end-to-end deep learning project implementing parameter-efficient fine-tuning of Google's Gemma-2-2B-IT model using QLoRA (Quantized Low-Rank Adaptation) for specialized code tutoring tasks, deployed with a production-ready FastAPI backend and modern web interface.

## 📋 Project Overview

This project demonstrates advanced techniques in Large Language Model (LLM) fine-tuning, specifically:
- **Parameter-Efficient Fine-Tuning (PEFT)** using Low-Rank Adaptation (LoRA)
- **4-bit Quantization** with bitsandbytes for memory-efficient training
- **Supervised Fine-Tuning (SFT)** on domain-specific instruction datasets
- **RESTful API deployment** with async inference capabilities
- **Real-time model serving** with GPU/MPS acceleration

## 🏗️ Architecture

### Model Specifications
- **Base Model**: `google/gemma-2-2b-it` (Gemma 2 - 2 Billion parameters, Instruction-Tuned)
- **Fine-Tuning Method**: QLoRA (4-bit Quantized Low-Rank Adaptation)
- **LoRA Configuration**:
  - Rank (r): 16
  - Alpha: 32
  - Target Modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - Dropout: 0.05
- **Quantization**: 4-bit NormalFloat (NF4) with double quantization
- **Training Framework**: Hugging Face Transformers + PEFT + TRL (Transformer Reinforcement Learning)

### System Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                     Client Interface                         │
│            (Modern Web UI with Real-time Updates)           │
└──────────────────┬──────────────────────────────────────────┘
                   │ HTTP/JSON
┌──────────────────▼──────────────────────────────────────────┐
│                   FastAPI Backend                            │
│  • Async Request Handling                                    │
│  • Model State Management                                    │
│  • Error Handling & Validation                               │
└──────────────────┬──────────────────────────────────────────┘
                   │
┌──────────────────▼──────────────────────────────────────────┐
│              Inference Engine                                │
│  • Base Model: Gemma-2-2B-IT                                │
│  • LoRA Adapters: Fine-tuned weights                        │
│  • Device: MPS/CUDA/CPU with auto-detection                 │
│  • Precision: FP16/FP32 mixed precision                     │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
gemma-code-tutor/
├── data/
│   ├── train.jsonl              # Training dataset (instruction-response pairs)
│   └── val.jsonl                # Validation dataset
├── training/
│   └── train_gemma_qlora.py     # QLoRA fine-tuning pipeline
├── eval/
│   └── eval_compare.py          # Model evaluation and comparison
├── outputs/
│   └── gemma-code-tutor-qlora/  # Fine-tuned LoRA adapters
│       ├── adapter_config.json  # LoRA configuration
│       ├── adapter_model.safetensors  # Trained adapter weights
│       └── tokenizer files      # Model tokenizer
├── app/
│   ├── main.py                  # FastAPI application
│   └── static/
│       ├── index.html           # Main chat interface
│       ├── comparison.html      # Model comparison page
│       └── metrics.html         # Training metrics dashboard
├── requirements.txt             # Python dependencies
└── README.md                    # Documentation
```

## 🔬 Technical Implementation

### Training Pipeline

**Data Preparation:**
- Format: JSONL with instruction-response pairs
- Preprocessing: Chat template application for Gemma's format
- Tokenization: Context length up to 2048 tokens
- Data collation: Dynamic padding with `DataCollatorForLanguageModeling`

**Training Configuration:**
```python
SFTConfig(
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,  # Mixed precision training
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    max_seq_length=2048
)
```

**Optimization Techniques:**
- Gradient checkpointing for memory efficiency
- Gradient accumulation for effective larger batch sizes
- Cosine learning rate scheduling with warmup
- 8-bit paged AdamW optimizer

### Inference Optimization

- **Model Loading**: Lazy loading with error handling
- **Device Management**: Automatic MPS/CUDA/CPU detection
- **Caching**: Single model instance with global state
- **Generation Parameters**:
  - Temperature: 0.2 (controlled randomness)
  - Top-p sampling: 0.9 (nucleus sampling)
  - Max new tokens: Configurable (default 256)

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (optional, recommended) or Apple Silicon (MPS)
- 16GB+ RAM recommended

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd gemma-code-tutor
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Requirements
```
torch>=2.0.0
transformers>=4.40.0
peft>=0.11.0
trl>=0.8.0
bitsandbytes>=0.43.0
accelerate>=0.30.0
datasets>=2.19.0
fastapi>=0.110.0
uvicorn[standard]>=0.29.0
```

## 🎯 Usage

### Training the Model

Fine-tune Gemma-2-2B on your custom dataset:

```bash
python training/train_gemma_qlora.py
```

**Training Features:**
- Automatic checkpoint saving
- Validation loss tracking
- TensorBoard logging
- Gradient clipping and monitoring
- Early stopping (optional)

**Expected Output:**
- Trained LoRA adapters in `outputs/gemma-code-tutor-qlora/`
- Training logs and metrics
- Intermediate checkpoints

### Running the API Server

Start the FastAPI backend:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**API Endpoints:**

- `GET /` - Main chat interface
- `GET /comparison` - Model comparison page
- `GET /metrics` - Training metrics dashboard
- `GET /api/status` - Model status check
- `POST /ask` - Generate code tutoring response

**Request Example:**
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How do I implement binary search in Python?",
    "code": "",
    "max_new_tokens": 256,
    "temperature": 0.2,
    "top_p": 0.9
  }'
```

**Response Example:**
```json
{
  "answer": "Binary search is an efficient algorithm for finding an item...\n\n```python\ndef binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    ...\n```"
}
```

### Web Interface

Access the interactive web UI at `http://localhost:8000`

**Main Features:**
- **Chat Interface** (`/`) - Real-time code tutoring with Q&A
- **Model Comparison** (`/comparison`) - Side-by-side base vs fine-tuned model testing
- **Metrics Dashboard** (`/metrics`) - Training performance and configuration visualization

**Interface Capabilities:**
- Real-time question-answer interaction
- Markdown rendering with code syntax highlighting
- Multi-page navigation system
- Interactive model comparison with dual panels
- Training loss visualization with Chart.js
- Configuration details and performance metrics
- Copy-to-clipboard functionality
- Responsive design with glassmorphism UI and animations

## 📊 Model Performance

### Fine-Tuning Results
- **Training Loss**: Progressive reduction across epochs
- **Validation Loss**: Monitored for overfitting prevention
- **Adapter Size**: ~40MB (vs 4.5GB base model)
- **Inference Speed**: ~2-5 tokens/second (MPS/CPU)

### Capabilities
✅ Explaining code snippets  
✅ Debugging assistance  
✅ Algorithm explanations  
✅ Best practices recommendations  
✅ Code generation with context  
✅ Programming concept clarification  

## 🛠️ Technology Stack

**Deep Learning:**
- PyTorch 2.0+
- Hugging Face Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- TRL (Transformer Reinforcement Learning)
- bitsandbytes (Quantization)

**Backend:**
- FastAPI (Async web framework)
- Uvicorn (ASGI server)
- Pydantic (Data validation)

**Frontend:**
- HTML5/CSS3/JavaScript
- Marked.js (Markdown rendering)
- Highlight.js (Code syntax highlighting)
- Font Awesome (Icons)

**DevOps:**
- Virtual environments
- Model versioning
- API documentation (FastAPI auto-docs)

## 🔍 Evaluation

Run model comparison and evaluation:

```bash
python eval/eval_compare.py
```

Evaluates:
- Response quality
- Code accuracy
- Instruction following
- Domain knowledge

## 📝 Key Learnings

1. **Parameter-Efficient Fine-Tuning**: LoRA enables fine-tuning with <1% of original parameters
2. **Quantization**: 4-bit quantization reduces memory by 75% with minimal accuracy loss
3. **Instruction Tuning**: Proper prompt formatting is critical for model performance
4. **Deployment**: Production LLM serving requires careful memory and latency management
5. **UX Design**: Async streaming and caching significantly improve user experience

## 🎓 Academic Context

This project demonstrates:
- Advanced neural network optimization techniques
- Transfer learning in large language models
- Production ML system design
- Full-stack ML application development
- Ethical AI deployment considerations

## 🙏 Acknowledgments

- Google Gemma Team for the base model
- Hugging Face for the transformers ecosystem
- Tim Dettmers for bitsandbytes
- FastAPI team for the excellent web framework

---

