# training/train_gemma_qlora.py

import os

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer
import torch


# -----------------------
# Config
# -----------------------

# For your Mac, you may want to start with the 2B model:
# MODEL_NAME = "google/gemma-2-2b-it"
# For Colab/GPU, you can bump to 7B:
MODEL_NAME = "google/gemma-2-7b-it"

DATA_TRAIN_PATH = "data/train.jsonl"
DATA_VAL_PATH = "data/val.jsonl"
OUTPUT_DIR = "outputs/gemma-code-tutor-qlora"


def load_code_qa_dataset():
    """
    Expects JSONL with fields: instruction, input, output.
    """
    data_files = {
        "train": DATA_TRAIN_PATH,
        "validation": DATA_VAL_PATH,
    }
    raw = load_dataset("json", data_files=data_files)
    return raw


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    has_cuda = torch.cuda.is_available()
    has_mps = torch.backends.mps.is_available()

    # Try to see if bitsandbytes is installed
    try:
        import bitsandbytes  # noqa: F401
        has_bnb = True
    except ImportError:
        has_bnb = False

    print(f"CUDA available: {has_cuda}")
    print(f"MPS available:  {has_mps}")
    print(f"bitsandbytes installed: {has_bnb}")

    # 1. Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load model
    if has_cuda and has_bnb:
        # ---- GPU path with bitsandbytes: real 4-bit QLoRA ----
        print("Using 4-bit quantization with bitsandbytes for QLoRA (GPU).")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
        )

        optim_name = "paged_adamw_8bit"
        use_fp16 = True
        use_bf16 = False

    else:
        # ---- CPU / Apple Silicon / no bitsandbytes path ----
        print(
            "Either CUDA is not available or bitsandbytes is not installed.\n"
            "Loading model WITHOUT 4-bit quantization. "
            "This is fine for testing on Mac, but for real QLoRA training use a GPU (e.g., Colab)."
        )

        if has_mps:
            device_map = {"": "mps"}
            torch_dtype = torch.float16
            print("Using Apple Silicon MPS with float16.")
        else:
            device_map = {"": "cpu"}
            torch_dtype = torch.float32
            print("Using CPU with float32.")

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

        optim_name = "adamw_torch"
        use_fp16 = False
        use_bf16 = False

    # 3. Load and format dataset
    dataset = load_code_qa_dataset()

    def format_example(example):
        """
        Turn {instruction, input, output} into a single 'text' field
        using the model's chat template.
        """
        user_content = example["instruction"]
        if "input" in example and example["input"] and example["input"].strip():
            user_content += "\n\nCode:\n" + example["input"]

        messages = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": example["output"]},
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        example["text"] = text
        return example

    dataset = dataset.map(format_example)

    # 4. LoRA config (works both on GPU and CPU/MPS; CPU is just slower)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # 5. Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,   # smaller for safety on Mac
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        num_train_epochs=1,             # start with 1 to sanity-check
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=5,
        evaluation_strategy="steps",
        eval_steps=20,
        save_steps=50,
        save_total_limit=2,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=True,
        optim=optim_name,
        report_to="none",
    )

    # 6. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=lora_config,
        tokenizer=tokenizer,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=512,
        packing=True,
    )

    # 7. Train
    trainer.train()

    # 8. Save adapter + tokenizer
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
