# eval/eval_compare.py

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

BASE_MODEL = "google/gemma-2-7b-it"
FT_MODEL_DIR = "outputs/gemma-code-tutor-qlora"


def load_model(path: str):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        device_map="auto",
    )
    return tokenizer, model


def generate_answer(tokenizer, model, question: str, code: str = "") -> str:
    user_content = question
    if code.strip():
        user_content += "\n\nCode:\n" + code

    messages = [{"role": "user", "content": user_content}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
        )

    # Strip the prompt part and decode only new tokens
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return answer.strip()


if __name__ == "__main__":
    question = "Explain what a Python list comprehension is and give an example."
    code = ""

    print("=== BASE MODEL ===")
    base_tok, base_model = load_model(BASE_MODEL)
    print(generate_answer(base_tok, base_model, question, code))

    print("\n=== FINE-TUNED MODEL ===")
    ft_tok, ft_model = load_model(FT_MODEL_DIR)
    print(generate_answer(ft_tok, ft_model, question, code))
