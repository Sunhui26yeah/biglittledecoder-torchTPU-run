#!/bin/bash
# smoke run; repository at 575447c2553951be5cebb75804cd90ff76b1b8aa; working directory: ~/biglittledecoder/repo/examples/pytorch
source ~/biglittledecoder/venv/bin/activate
cd ~/biglittledecoder/repo/examples/pytorch
export CUDA_VISIBLE_DEVICES=0 WANDB_DISABLED=true HF_HOME=~/biglittledecoder/hf PYTHONUNBUFFERED=1
exec python translation/run_translation.py --metric_for_best_model bleu --greater_is_better True --predict_with_generate --num_beam 1 --save_total_limit 5 --load_best_model_at_end --logging_steps 500 --output_dir ./temp --dataset_name iwslt2017 --dataset_config iwslt2017-de-en --source_lang de --target_lang en --model_name_or_path bild --evaluation_strategy epoch --save_strategy epoch --do_eval --per_device_eval_batch_size 1 --fallback_threshold 0.6 --rollback_threshold 5.0 --large kssteven/mT5-large-iwslt2017-de-en --small kssteven/mT5-small-iwslt2017-de-en-bild-aligned --max_eval_samples 50
