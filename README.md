```bash

python -m venv .venv && source .venv/bin/activate && pip install -U torch transformers datasets accelerate sentencepiece tqdm

python check_mps.py

PYTORCH_ENABLE_MPS_FALLBACK=1 BASE_MODEL=ku-nlp/gpt2-medium-japanese-char OUT_DIR=out_zenz_like_mps MAX_LEN=192 TRAIN_LIMIT=200000 EVAL_LIMIT=20000 BATCH_SIZE=1 GRAD_ACCUM=16 LR=2e-5 EPOCHS=1 python train_zenz_mps.py

```
