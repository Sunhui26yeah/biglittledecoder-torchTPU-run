#!/bin/bash
# planned command; replaced after the run by the exact one recorded on the VM
cd ~/biglittledecoder/repo/examples/pytorch
python translation/run_translation.py --metric_for_best_model bleu --greater_is_better True --predict_with_generate --num_beam 1 --save_total_limit 5 --load_best_model_at_end --logging_steps 500 --output_dir ./temp --dataset_name iwslt2017 --dataset_config iwslt2017-de-en --source_lang de --target_lang en --model_name_or_path bild --evaluation_strategy epoch --save_strategy epoch --do_eval --per_device_eval_batch_size 1 --fallback_threshold 0.6 --rollback_threshold 5.0 --large kssteven/mT5-large-iwslt2017-de-en --small kssteven/mT5-small-iwslt2017-de-en-bild-aligned --max_eval_samples 50
