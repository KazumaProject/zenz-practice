import os
import math
import inspect
from dataclasses import dataclass
from typing import Dict, List, Optional, Iterable

import torch
from torch.utils.data import IterableDataset
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

# ---- Zenz-like markers (Unicode Private Use Area) ----
IN_MARK = "\uEE00"   # <IN>
OUT_MARK = "\uEE01"  # <OUT>
CTX_MARK = "\uEE02"  # <CTX>


# -----------------------------
# Utilities
# -----------------------------
def build_prompt(left_context: Optional[str], inp: str, out: str) -> str:
    parts: List[str] = []
    if left_context:
        parts.append(CTX_MARK)
        parts.append(left_context)
    parts.append(IN_MARK)
    parts.append(inp)
    parts.append(OUT_MARK)
    parts.append(out)
    return "".join(parts)


def find_subseq(haystack: List[int], needle: List[int]) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    last = len(haystack) - len(needle)
    for i in range(last + 1):
        if haystack[i : i + len(needle)] == needle:
            return i
    return -1


def make_training_arguments(**kwargs) -> TrainingArguments:
    """Pass only supported kwargs to TrainingArguments (version-safe)."""
    sig = inspect.signature(TrainingArguments.__init__)
    valid = set(sig.parameters.keys())
    valid.discard("self")
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return TrainingArguments(**filtered)


def make_trainer(**kwargs) -> Trainer:
    """Pass only supported kwargs to Trainer (version-safe)."""
    sig = inspect.signature(Trainer.__init__)
    valid = set(sig.parameters.keys())
    valid.discard("self")
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return Trainer(**filtered)


def safe_resize_token_embeddings(model, new_size: int):
    """
    If mean_resizing is supported, disable it to avoid the warning.
    Otherwise fall back to default behavior.
    """
    sig = inspect.signature(model.resize_token_embeddings)
    if "mean_resizing" in sig.parameters:
        return model.resize_token_embeddings(new_size, mean_resizing=False)
    return model.resize_token_embeddings(new_size)


# -----------------------------
# Streaming dataset (train only)
# -----------------------------
class ZenzStreamingDataset(IterableDataset):
    """
    Streams Miwa-Keita/zenz-v2.5-dataset (train only).
    Computes loss ONLY after OUT_MARK (output part).

    IMPORTANT:
      - Trainer may require __len__ OR max_steps for IterableDataset.
      - We implement __len__ if limit is provided.
    """

    def __init__(
        self,
        tokenizer,
        max_length: int,
        limit: int,  # make it REQUIRED for safety
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.limit = int(limit)

        self.ds = load_dataset("Miwa-Keita/zenz-v2.5-dataset", split="train", streaming=True)
        self.out_mark_ids = self.tokenizer(OUT_MARK, add_special_tokens=False)["input_ids"]

    def __len__(self) -> int:
        return self.limit

    def __iter__(self) -> Iterable[Dict[str, torch.Tensor]]:
        n = 0
        for ex in self.ds:
            left = ex.get("left_context", None)
            inp = ex.get("input", "") or ""
            out = ex.get("output", "") or ""

            text = build_prompt(left, inp, out)

            enc = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False,
            )
            input_ids: List[int] = enc["input_ids"]

            labels = input_ids.copy()
            out_pos = find_subseq(input_ids, self.out_mark_ids)
            if out_pos >= 0:
                cut = out_pos + len(self.out_mark_ids)
                for i in range(min(cut, len(labels))):
                    labels[i] = -100
            else:
                labels = [-100] * len(labels)

            yield {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            }

            n += 1
            if n >= self.limit:
                break


# -----------------------------
# Data collator (right padding)
# -----------------------------
@dataclass
class DataCollatorForCLM:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(f["input_ids"].shape[0] for f in features)

        def pad_1d(x: torch.Tensor, pad_val: int) -> torch.Tensor:
            if x.shape[0] == max_len:
                return x
            pad = torch.full((max_len - x.shape[0],), pad_val, dtype=x.dtype)
            return torch.cat([x, pad], dim=0)

        input_ids = torch.stack([pad_1d(f["input_ids"], self.pad_token_id) for f in features])
        labels = torch.stack([pad_1d(f["labels"], -100) for f in features])
        attention_mask = torch.stack([pad_1d(f["attention_mask"], 0) for f in features])
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


# -----------------------------
# Device selection (M2/MPS)
# -----------------------------
def get_best_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    base_model = os.environ.get("BASE_MODEL", "ku-nlp/gpt2-medium-japanese-char")
    out_dir = os.environ.get("OUT_DIR", "out_zenz_like_mps")

    max_len = int(os.environ.get("MAX_LEN", "192"))

    # REQUIRED: prevents infinite streaming and enables __len__/max_steps logic
    train_limit = os.environ.get("TRAIN_LIMIT", "").strip()
    if not train_limit:
        raise ValueError("TRAIN_LIMIT is required (e.g., TRAIN_LIMIT=200000).")
    train_limit = int(train_limit)

    batch_size = int(os.environ.get("BATCH_SIZE", "1"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "16"))
    lr = float(os.environ.get("LR", "2e-5"))
    weight_decay = float(os.environ.get("WEIGHT_DECAY", "0.1"))
    save_steps = int(os.environ.get("SAVE_STEPS", "1000"))
    logging_steps = int(os.environ.get("LOGGING_STEPS", "50"))
    warmup_steps = int(os.environ.get("WARMUP_STEPS", "0"))

    # We set max_steps explicitly to satisfy Trainer validation for IterableDataset.
    # steps_per_epoch = ceil(N / (batch_size * grad_accum))
    epochs = float(os.environ.get("EPOCHS", "1.0"))
    steps_per_epoch = math.ceil(train_limit / max(1, batch_size * grad_accum))
    max_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))

    force_cpu = os.environ.get("FORCE_CPU", "0") == "1"
    device = "cpu" if force_cpu else get_best_device()

    print("Base model:", base_model)
    print("Output dir:", out_dir)
    print("Device:", device)
    print("MAX_LEN:", max_len)
    print("TRAIN_LIMIT:", train_limit)
    print("BATCH_SIZE:", batch_size, "GRAD_ACCUM:", grad_accum)
    print("EPOCHS:", epochs, "MAX_STEPS:", max_steps)

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.add_special_tokens({"additional_special_tokens": [IN_MARK, OUT_MARK, CTX_MARK]})

    model = AutoModelForCausalLM.from_pretrained(base_model)
    safe_resize_token_embeddings(model, len(tokenizer))
    model.to(device)

    train_ds = ZenzStreamingDataset(
        tokenizer=tokenizer,
        max_length=max_len,
        limit=train_limit,
    )

    args = make_training_arguments(
        output_dir=out_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        logging_steps=logging_steps,
        save_steps=save_steps,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        fp16=False,
        bf16=False,
        dataloader_num_workers=0,
        # no eval
        evaluation_strategy="no",
        eval_strategy="no",
        # Critical for IterableDataset validation
        max_steps=max_steps,
        # Some versions require this to avoid conflict warnings; it's fine either way.
        num_train_epochs=1.0,
    )

    trainer = make_trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=DataCollatorForCLM(pad_token_id=tokenizer.pad_token_id),
    )

    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)
    print("Saved:", out_dir)


if __name__ == "__main__":
    main()
