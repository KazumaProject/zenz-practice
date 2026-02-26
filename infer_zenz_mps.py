import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

IN_MARK = "\uEE00"
OUT_MARK = "\uEE01"
CTX_MARK = "\uEE02"

def hira_to_kata(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if 0x3041 <= o <= 0x3096:
            out.append(chr(o + 0x60))
        else:
            out.append(ch)
    return "".join(out)

def build_prompt(left_context: str, input_hira: str) -> str:
    # 推論は「ひらがな入力OK」→ モデル入力はカタカナに正規化（再現寄り）
    inp = hira_to_kata(input_hira)
    if left_context:
        return f"{CTX_MARK}{left_context}{IN_MARK}{inp}{OUT_MARK}"
    return f"{IN_MARK}{inp}{OUT_MARK}"

def get_best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def main():
    model_dir = os.environ.get("MODEL_DIR", "out_zenz_like_mps")
    left_context = os.environ.get("LEFT_CONTEXT", "")
    input_hira = os.environ.get("INPUT_HIRA", "きょうはいいてんきです")
    max_new = int(os.environ.get("MAX_NEW_TOKENS", "64"))

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = get_best_device()
    model.to(device)
    model.eval()

    prompt = build_prompt(left_context, input_hira)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,  # IME用途：まずは決定的に
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    text = tokenizer.decode(out_ids[0], skip_special_tokens=False)
    gen = text[len(prompt):]
    print(gen)

if __name__ == "__main__":
    main()
