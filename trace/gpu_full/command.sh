#!/bin/bash
# full run; repository at 9181e649c55709570d323357d9a1f518a5fab273; working directory: ~/biglittledecoder/repo/examples/pytorch
source ~/biglittledecoder/venv/bin/activate
cd ~/biglittledecoder/repo/examples/pytorch
export CUDA_VISIBLE_DEVICES=0 WANDB_DISABLED=true HF_HOME=~/biglittledecoder/hf PYTHONUNBUFFERED=1
exec python run_bild_translation.py --model bild --small kssteven/mT5-small-iwslt2017-de-en-bild-aligned --large kssteven/mT5-large-iwslt2017-de-en --dataset_name iwslt2017 --source_lang de --target_lang en --dataset_config iwslt2017-de-en --bild_rollback 5.0 --bild_fallback 0.6
