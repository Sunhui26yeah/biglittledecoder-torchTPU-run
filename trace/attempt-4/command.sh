#!/bin/bash
# planned command; replaced after the run by the exact one recorded on the VM
cd ~/biglittledecoder/repo/examples/pytorch
python run_bild_translation.py --model bild --small kssteven/mT5-small-iwslt2017-de-en-bild-aligned --large kssteven/mT5-large-iwslt2017-de-en --dataset_name iwslt2017 --source_lang de --target_lang en --dataset_config iwslt2017-de-en --bild_rollback 5.0 --bild_fallback 0.6
