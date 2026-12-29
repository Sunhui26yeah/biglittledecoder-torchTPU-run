# SELECTION

**SLUG:** `biglittledecoder`
**Paper:** Speculative Decoding with Big Little Decoder (BiLD), arXiv 2302.07863
**Code:** https://github.com/kssteven418/BigLittleDecoder @ `ad37f5641d403c955e7e7c90d946b0ebc3986eb1`

## Candidates

The headline claim is faster generation (up to 2.12x) with little or no quality loss, supported by Table 1. All models and datasets below are public and ungated. Weights are float32 (large + small model), so all four pairs fit in 16 GB.

| Candidate (Table 1, aligned BiLD) | Models | Data | Reported quality, vanilla -> BiLD | Weights | Estimated run time | Fits v5e-1 | Script in repo |
|---|---|---|---|---|---|---|---|
| **IWSLT 2017 De-En (chosen)** | mT5-large + mT5-small | 888 validation sentences | BLEU 40.32 -> 40.24 (1.62x) / 39.13 (1.78x) | 6.1 GB | GPU about 10 min; TPU 1-3 h | yes | yes: `run_bild_translation.py`, and the README gives this exact command |
| WMT 2014 De-En | mT5-large + mT5-small | 3,000 validation sentences | BLEU 31.38 -> 31.26 (1.47x) / 30.33 (1.70x) | 6.1 GB | about 4-5 times IWSLT; may exceed 4 h on the TPU | yes | yes, same script |
| XSUM | T5-large + T5-small | about 11,300 validation documents | ROUGE-L 35.08 -> 35.05 (1.50x) / 33.95 (1.80x) | 3.2 GB | more than 4 h | yes | no BiLD summarization script |
| CNN/DailyMail | T5-large + T5-small | about 13,400 validation documents | ROUGE-L 41.54 -> 41.52 (1.85x) / 40.96 (2.12x) | 3.2 GB | more than 4 h | yes | no BiLD summarization script |

Run times are estimates made before any run.

## Chosen: aligned BiLD on IWSLT 2017 De-En

Table 1 reports this experiment, and it supports the headline claim: BiLD keeps the quality of the large model. It is the experiment for which the README gives the command, and it is the smallest one, so it fits the time limit even if decoding on the TPU is much slower. CNN/DailyMail has the highest speedup (2.12x), but the repository ships no script for it. The aligned small model is used because the paper's best results use it. No permission is needed.

### Command (README, with its placeholders filled in)

Working directory `examples/pytorch`:

```
CUDA_VISIBLE_DEVICES=0 python run_bild_translation.py --model bild \
    --small kssteven/mT5-small-iwslt2017-de-en-bild-aligned --large kssteven/mT5-large-iwslt2017-de-en \
    --dataset_name iwslt2017 --dataset_config iwslt2017-de-en --source_lang de --target_lang en \
    --bild_rollback 5.0 --bild_fallback 0.6
```

| Setting | Value | Source |
|---|---|---|
| Rollback threshold | 5.0 | default of `T5BiLDModel`; README range 2-5, paper range for translation 1-10 (Sec. 7.1.2) |
| Fallback threshold | 0.6 | default of `T5BiLDModel`; paper range for translation 0.5-0.9 (Sec. 7.1.2) |
| Small-model window | at most 10 tokens | code default; Sec. 7.1.2 |
| Batch size | 1 | set by the script; Sec. 4.1 |
| Decoding | greedy (`--num_beam 1`), max length 128 | set by the script; script default |
| Evaluation set | full validation split, 888 sentences | set by the script |
| Seed | 42 | default of the HuggingFace trainer |
| dtype | float32 | checkpoints and code default |

The paper does not say which thresholds produced each row of Table 1, so the reference is the GPU run of the original code, not the paper's number.

This experiment is inference only. It has no training steps, no training loss and no checkpoint save. One "step" is one evaluation sentence (batch size 1).

**Smoke runs.** `run_bild_translation.py` only builds a command line for `translation/run_translation.py` and does not accept a cap. Smoke runs therefore call `translation/run_translation.py` with the same arguments the wrapper builds, plus `--max_eval_samples 50`: 50 steps and one evaluation.

**Exit code.** The wrapper ignores the exit code of the script it calls, so its own exit code 0 does not prove success. A.1 also requires that the log has no traceback and that `eval_results.json` was written.

## Consistency criteria (Part A.3)

Fixed before the first TPU run. TPU full run against one GPU full run of the original code, same seed, using the values the original code writes to `eval_results.json`.

| ID | Metric | Threshold | Why |
|---|---|---|---|
| F1 | `eval_bleu` | absolute difference <= 0.12 BLEU | BLEU is the paper's quality metric for translation (Table 1, Figure 4). In Table 1 the largest drop that the paper still labels as no degradation is 0.12 (WMT, 31.38 -> 31.26), and the "about 1 point" setting starts at a drop of 0.58. A hardware difference within 0.12 cannot change a conclusion of the table. |
| F2 | `eval_gen_len` | relative difference <= 1% | Mean output length. BLEU has a length penalty, and early stops or runaway outputs are the typical failure of a broken decoder cache. |
| F3 | `eval_loss` | relative difference <= 2% | Teacher-forced loss. It checks the forward pass directly, without decoding. BiLD computes it with whichever model (large or small) produced the last token of the sentence, so it also detects changes in the fallback behaviour. That is why the threshold is not tighter. |
| F4 | `eval_samples` | equal (888) | Same evaluation set. |

Decoding is greedy and deterministic, so the two runs should differ only where rounding flips a near-tie.

**Smoke check** (first 50 sentences, against the GPU smoke run). BLEU on 50 sentences is noisy: one changed sentence can move it by several tenths.

| ID | Metric | Threshold |
|---|---|---|
| S1 | `eval_bleu` | absolute difference <= 1.0 (the "about 1 point" that the paper treats as small, Table 1) |
| S2 | `eval_gen_len` | relative difference <= 2% |
| S3 | `eval_loss` | relative difference <= 2% |
| S4 | `eval_samples` | equal (50) |

Run time is reported but is not a criterion: the paper's speedup is a claim about GPUs, and performance is not a goal of this migration.
