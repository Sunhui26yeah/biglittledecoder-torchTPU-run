#!/bin/bash
# failed setup step on the TPU VM; working directory ~/biglittledecoder
pkill -f '^/home/huisun/biglittledecoder/venv/bin/python -$'; sleep 1
rm -f ~/biglittledecoder/hf/hub/models--kssteven--mT5-large-iwslt2017-de-en/blobs/*.incomplete
~/biglittledecoder/venv/bin/pip install -q hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
# pre-download checkpoints (config, weights) and dataset
export HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HOME=~/biglittledecoder/hf; cd ~/biglittledecoder; HN=tpu
echo "=== $(date -u +%FT%TZ) [$HN] STEP: download checkpoints, tokenizer, dataset"
~/biglittledecoder/venv/bin/python - 2>&1 <<'E' | grep -v -E 'it/s\]|B/s\]|examples/s\]'
from transformers import AutoConfig, T5Tokenizer
from transformers.utils import cached_file
for m in ("kssteven/mT5-small-iwslt2017-de-en-bild-aligned", "kssteven/mT5-large-iwslt2017-de-en"):
    print(cached_file(m, "config.json")); print(cached_file(m, "pytorch_model.bin"))
t = T5Tokenizer.from_pretrained("google/mt5-small"); print("tokenizer", len(t))
from datasets import load_dataset
print(load_dataset("iwslt2017", "iwslt2017-de-en"))
import evaluate; print(evaluate.load("sacrebleu").compute(predictions=["a b c d e"], references=[["a b c d e"]])["score"])
E
ec=${PIPESTATUS[0]}; echo "=== $(date -u +%FT%TZ) [$HN] EXIT $ec"; du -sh ~/biglittledecoder/hf; exit $ec
