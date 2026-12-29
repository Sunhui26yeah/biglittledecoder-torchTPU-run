# MIGRATION LOG: biglittledecoder

## Machines (checked with `gcloud ... describe`, 2026-12-29T01:53Z, before first use)

| Role | Name | Zone | Accelerator | Image / runtime | Environment used |
|---|---|---|---|---|---|
| TPU (target) | `issta-v5e1` | us-south1-a | `v5litepod-1` (TPU v5e, 1 chip, topology 1x1), health HEALTHY | `v2-alpha-tpuv5-lite` | Python 3.12, torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.55, numpy 2.6.0, tokenizers 0.15.2 |
| GPU (reference) | `issta-g2` | us-east4-a | `g2-standard-8`, 1 x NVIDIA L4 (23,034 MiB), driver 580.196.07 | Deep Learning VM, Ubuntu 22.04, CUDA 12.9, 150 GB disk | Python 3.10.12, torch 1.12.1+cu116, numpy 1.26.4, tokenizers 0.13.3 |

Both match the specified hardware. Both environments use the transformers version bundled in the repository (4.25.0.dev0), datasets 2.17.1, evaluate 0.4.1, sacrebleu 1.5.1 and huggingface-hub 0.23.4. Full lists: `pip_freeze.txt` in the trace directories.

## Attempts

| # | Type | SHA run | PR | Start - end (UTC) | Exit | Wall (s) | Outcome | Attempt issue | Error issue | Change that followed |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | setup | 8aaa4e4 | none | 02:02:16 - 02:03:33 | 1 | 77 | checkpoint download timed out | #4 | [E4] #5 | longer timeout and parallel download (no repository change) |
| 1 | setup | 9181e64 | none | 02:06:58 - 02:08:11 | 1 | 73 | `evaluate` needs `tokenizers`, which I had left out | #7 | [E6] #8 | install tokenizers 0.15.2 (no repository change) |
| 2 | smoke | 46df334 | #9 (merged) | 02:09:21 - 02:09:22 | 1 | 0.9 | original code: rejects tokenizers 0.15.2 at import | #10 | [E7] #11 | 7059309, a55bad7, b7079f0 |
| 3 | smoke | 575447c | #14 (merged) | 02:14:30 - 02:17:12 | 0 | 162.6 | completed on the TPU, S1-S4 passed | - | warnings only | none |
| 4 | full | 9f25788 | #15 (merged) | 02:17:56 - 02:49:41 | 0 | 1905.2 | completed, F1-F4 passed: **Part A holds** | - | warnings only | none |

GPU reference runs (original code, not attempts):

| Run | Start - end (UTC) | Exit | Wall (s) | BLEU | Output length | Loss |
|---|---|---|---|---|---|---|
| GPU smoke (50 sentences) | 02:09:13 - 02:10:01 | 0 | 48.4 | 46.7075 | 23.0 | 1.5073037 |
| GPU full (888 sentences) | 02:13:08 - 02:23:01 | 0 | 593.0 | 38.9081 | 28.7827 | 1.8275605 |

## Excluded intervals for agent operation time (runs, launch to end)

- 02:09:13 - 02:10:01 (GPU smoke; attempt 2 falls inside it)
- 02:13:08 - 02:49:41 (GPU full, attempts 3 and 4, overlapping)

There were no waits for a reply and no emails: no permission was needed and no estimate exceeded 5 hours. No data was deleted to free disk space.

## Decisions

- **Python 3.12.** The VM's default Python is 3.10, so the environment uses 3.12, as the task prescribes. That forced the newer `tokenizers`, because no release below 0.14 has a Python 3.12 wheel.
- **torch 2.15.0** was pinned: it is the newest version named in the changelog of torch_tpu 0.3.0.
- **Matmul precision.** TorchTPU starts in `medium`, which rounds float32 inputs to bfloat16. This was found from the setup check and the documentation before the first smoke run of the migrated code, measured with a probe (`trace/probes/`), and changed to `highest`. No attempt ran with `medium` on the full model pair.
- **Smoke cap.** The wrapper script accepts no cap, so smoke runs call the script it wraps, with the same arguments plus `--max_eval_samples 50`.
- **Download on the TPU VM.** I stopped my own slow retry of the checkpoint download (about 6 MB/s) and restarted it with `hf_transfer`. That stop was deliberate and is not recorded as an error.
- **GitHub Actions** are turned off in this repository, because the upstream code brings its own CI workflows.
- **Commit trailers** name Claude Opus 5.5 because the task fixes that text. The model that did the work is Claude Opus 5.6.

## Final state

- **Final commit:** the head of `main` (the last commits add these records). The code has been final since PR #14 was merged; PR #15 changed no code.
- **Part A holds.**
  - **A.1 Completes:** attempt 4 exited with code 0, without a traceback, and wrote `eval_results.json`. The log shows `device: tpu:0`.
  - **A.2 Unchanged experiment:** the command is identical to the GPU's: README command, batch size 1, greedy decoding, thresholds 0.6 / 5.0, 888 validation sentences, seed 42, float32.
  - **A.3 Consistent:**

    | Metric | TPU | GPU | Difference | Threshold | Pass |
    |---|---|---|---|---|---|
    | F1 `eval_bleu` | 38.9081 | 38.9081 | 0.0000 | <= 0.12 | yes |
    | F2 `eval_gen_len` | 28.7827 | 28.7827 | 0.0000% | <= 1% | yes |
    | F3 `eval_loss` | 1.8275604 | 1.8275605 | 0.000007% | <= 2% | yes |
    | F4 `eval_samples` | 888 | 888 | 0 | equal | yes |
- **First completed on the TPU:** attempt 3 (smoke). **First met the consistency criteria:** attempt 3 (smoke check), attempt 4 (full criteria).
- **Run time of the final successful TPU full run (attempt 4):** 1905.2 s.
- **Run time of the GPU full run:** 593.0 s.
- Total over all TPU attempts (0-4): 2219 s. This is not the run time of the experiment.
- Both VMs are stopped.
