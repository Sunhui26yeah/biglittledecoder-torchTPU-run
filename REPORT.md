# Big Little Decoder on a TPU v5e with TorchTPU

**The migration succeeded.** BiLD translation on IWSLT 2017 De-En runs on one TPU v5e chip and meets all four consistency criteria. BLEU and mean output length are identical to a GPU run of the original code. It took 5 attempts (0 to 4), two of which were failed setup steps, and 3 code changes (+11/-2 lines in 3 original files).

- **Run time of the final successful TPU full run (attempt 4): 1905 s (31.8 min)**, from process launch to exit
- **Run time of the GPU full run: 593 s (9.9 min)**

## Experiment

Aligned BiLD with mT5-large and mT5-small on the 888 validation sentences of IWSLT 2017 De-En (Table 1 of the paper). It uses the README command with rollback threshold 5.0 and fallback threshold 0.6, which are the code's defaults, batch size 1, greedy decoding and float32. The choice is explained in `SELECTION.md`.

## TPU against GPU (full runs)

| Metric | TPU | GPU | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| F1 BLEU | 38.9081 | 38.9081 | 0.0000 | 0.12 | yes |
| F2 mean output length (tokens) | 28.7827 | 28.7827 | 0.0000% | 1% | yes |
| F3 teacher-forced loss | 1.8275604 | 1.8275605 | 0.000007% | 2% | yes |
| F4 sentences evaluated | 888 | 888 | 0 | equal | yes |

**Why these thresholds.** BLEU is the paper's quality metric for translation. In Table 1 the largest drop that the paper still labels as no degradation is 0.12 BLEU (WMT, 31.38 to 31.26). The paper gives no output lengths or losses, so the thresholds for F2 and F3 are my own choice: they catch a broken decoder cache (F2) and errors in the forward pass or the fallback behaviour (F3). The criteria were committed before the first TPU run and were not changed.

**Limits of the comparison**

- The original code saves only these totals, not the translations, so the two runs were not compared sentence by sentence.
- The paper reports BLEU 40.24 (1.62x speedup) and 39.13 (1.78x) for this row, without the thresholds it used. The GPU reference, 38.91, is 0.22 below the second one.
- The paper's speedup claim was not tested, because the large model alone was not run. On the TPU this experiment is 3.2 times slower than on the GPU.

This experiment is inference only, so there are no training-loss curves. `curves.pdf` shows the evaluation progress of both full runs and their final metrics.

## Attempts

| Attempt | Type | Outcome | Exit | Wall time | Attempt issue | Error issue | Fixed by | PR |
|---|---|---|---|---|---|---|---|---|
| 0 | setup | checkpoint download timed out | 1 | 77 s | [#4](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/4) | E4 [#5](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/5) | longer timeout, parallel download | - |
| 1 | setup | `evaluate` cannot be imported without `tokenizers` | 1 | 73 s | [#7](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/7) | E6 [#8](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/8) | install `tokenizers` 0.15.2 | - |
| 2 | smoke | original code stops at its `tokenizers` version check | 1 | 0.9 s | [#10](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/10) | E7 [#11](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/issues/11) | the three commits below | [#9](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/pull/9) |
| 3 | smoke | passes the smoke check, same BLEU as the GPU | 0 | 163 s | - | - | - | [#14](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/pull/14) |
| 4 | full | **meets all of Part A** | 0 | 1905 s | - | - | - | [#15](https://github.com/Sunhui26yeah/biglittledecoder-torchTPU-run/pull/15) |

## Code changes

| Commit | Change | Trigger |
|---|---|---|
| `7059309` | allow `tokenizers` up to 0.15 (`setup.py`, `dependency_versions_table.py`) | `ImportError` in attempt 2. No release below 0.14 has a Python 3.12 wheel |
| `a55bad7` | select the TPU when there is no GPU (`training_args.py`) | silent: the original code would have run on the CPU. Found by reading the code after attempt 2 |
| `b7079f0` | full float32 matmul precision on the TPU (`training_args.py`) | silent: TorchTPU rounds float32 matmul inputs to bfloat16 by default. Found in the documentation and measured with a probe |

The BiLD generation code itself (fallback, rollback, growing cache) needed no change.

**The precision setting gives no error when it is wrong.** On 4 validation sentences, the small model's logits differed from CPU float32 by up to 0.16 with the default setting and by 0.00005 with full precision, at the same speed (`trace/probes/`). BiLD compares token probabilities with a threshold, so errors of that size can change its decisions. I did not run the full experiment with the default setting, so its effect on BLEU is unknown.

**Speed.** Every new tensor shape is compiled once, and the cache grows with each token. The full run compiled 46,480 programs, and 99.7% of program lookups were served from the compilation cache.

## Errors

18 distinct errors or warnings (11 errors, 7 warnings) in 36 occurrences. Each has its own issue, and all are closed.

| By | Distinct (occurrences) |
|---|---|
| Category | env 8 (19), infra 4 (4), tooling 3 (3), portability 1 (4), data 1 (4), numerics 1 (2) |
| Host (distinct: host of the first occurrence) | GPU VM 7 (13), TPU VM 6 (18), local 5 (5) |
| Phase (distinct: phase of the first occurrence) | selection and setup 13 (15), migration 4 (20), reporting 1 (1) |

- **Fixed in the code:** E7 (`tokenizers` version check).
- **Fixed in the environment, a command or a local script:** E1 and E6 (`tokenizers`), E4 (download timeout), E5 (no `venv` or `pip` on the GPU VM), E9, E16, E17 (local tools).
- **Succeeded on retry:** E2 (no GPU capacity in the zone, six failed starts), E8 (SSH while the VM was booting), E18 (PR merge right after a push).
- **Ignored, closed as not planned:** E3 (packaging metadata), E10 to E14 (deprecation notices in the original code, printed on both devices), E15 (TorchTPU's notice that full precision may be slower).
- **Outside any attempt (first occurrence):** E1, E2, E3, E5, E8 to E14, E16, E17. **Still open:** none.
- **Gap in the record:** the stderr of the failed merge in E18 was not kept, so its cause is a guess.

## Cost

| Machine | Hours | Price per hour | Cost |
|---|---|---|---|
| TPU v5e | 0.903 | $1.20 | $1.08 |
| g2-standard-8 (L4) | 0.344 | $0.8536 | $0.29 |

Hours run from the start command to the end of the stop command. They include setup, failed attempts and idle time, so they are not the run time of the experiment.

| Phase | API calls | Input | Cache write | Cache read | Output | Cost | Elapsed (min) | Runs excluded (min) | Agent operation (min) |
|---|---|---|---|---|---|---|---|---|---|
| selection and setup | 20 | 42 | 185,497 | 1,897,370 | 34,951 | $2.56 | 9.3 | 0.0 | 9.3 |
| migration | 24 | 52 | 76,304 | 4,805,274 | 34,889 | $2.27 | 47.4 | 37.4 | 10.1 |
| reporting | 5 | 12 | 12,921 | 1,215,408 | 9,086 | $0.53 | 4.8 | 0.0 | 4.8 |
| **total** | 49 | 106 | 274,722 | 7,918,052 | 78,926 | $5.36 | 61.5 | 37.4 | 24.2 |

- Token costs use the Claude Opus 5.5 list prices set in the task. The session ran on `claude-opus-5-6`, with a few calls by a `claude-haiku-5-5` subagent, so the real bill may differ.
- Attempt 0 was a setup step, so the migration phase starts there.
- Agent operation time excludes every run from launch to end, as the task defines it. The agent also worked during the full runs, so its true working time is longer.
- Usage stops when the transcript was copied, just before this report was committed.
