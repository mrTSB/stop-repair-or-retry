# Frozen A/B/C: full 1,024-question held-out evaluation

**Completed and graded November 29, 2026.** All 1,024 reserved questions and all 3,072 policy outcomes are included, with no exclusions. The complete blinded paid-observation replay and all 17,904 archived input checksums passed before reference answers were opened. No test-driven fitting or architecture changes were made.

| Policy | Correct | Accuracy | Mean logical compute |
|---|---:|---:|---:|
| A | 575/1,024 | 56.15% | 1,085.39 |
| B | 696/1,024 | 67.97% | 3,883.13 |
| C | 674/1,024 | 65.82% | 3,148.44 |

C uses **18.92% less compute than B**, with **2.15 percentage points lower accuracy** (paired 95% bootstrap interval: 0.78–3.52 points lower). This supports a cost/accuracy tradeoff, not equal or superior accuracy. A is cheapest. The proxy is parameter-weighted token work, not dollars, elapsed time or measured FLOPs; see the full report for the formula and total-parameter sensitivity.

- [Full report](RESULTS.md), [accuracy/compute chart](graded/comparison.png), [subject chart](graded/by-subject.png), and corresponding PDF files.
- [Summary with confidence intervals](graded/summary.json), [all per-question outcomes](graded/per-question.json), [CSV comparison](graded/comparison.csv).
- **[Complete labeled test set](data/test-questions.jsonl)**: all original 1,024 reserved questions, including answers (512 math, 256 chemistry, 256 physics). This is the existing reserved split now evaluated, not a newly sampled dataset. Its original hash is checked against the frozen protocol.
- [Label-free inference inputs](data/test-public.jsonl): exact public fields used in collection, with answers blanked.
- [Complete experiment evidence archive](heldout-study.tar.gz): original response journals, all decisions, neural caches, selected A/B/C checkpoints, frozen protocol, audits, operational receipts/logs, collection/grading/reporting scripts and chart artifacts. Original bytes are preserved; [archive-manifest.json](archive-manifest.json) records every member's size and SHA-256.
- [Prospective adapter and grading sources](scripts/extensions/): exact new extension sources used with the frozen upstream runtime.
- [Task-only provider billing](billing-task-only.json). Reported total task usage was **$10.54**, including $0.49165353 of earlier work, within the approved $15 cap. All evaluation GPU workers stopped. Account-wide billing/app/volume inventories concerning unrelated projects are omitted; experimental evidence and the task-specific cost receipt are included.

## Verify and inspect

From this directory, using Python 3.12 or newer:

```bash
python verify_bundle.py
mkdir extracted
# Preserves the archived file names and exact contents.
tar -xzf heldout-study.tar.gz -C extracted
```

The verifier checks archive/member hashes, full-panel membership, final decision/response hashes, preserved prefixes across interruptions, frozen checkpoints/public inputs, the labeled reference hash, published output identity, correct counts and mean compute. It does not execute pickles, make paid requests or retrain models. This integrity verification complements the original completed full policy replay; it does not rerun that neural replay itself.

The evidence archive contains `heldout-test-20261127/collection/complete.json`, `graded/complete.json`, `input-integrity-after.json` and all original protocol files. Grading completed only after the audit; an earlier automatic monitor timeout delayed grading and is documented in the report. Transport interruptions preserved all completed responses and resumed only missing requests.

## Runtime and provenance

For another full policy replay, use the [frozen abc-runtime-2026-11-25 release](https://github.com/mrTSB/stop-repair-or-retry/releases/tag/abc-runtime-2026-11-25) and its [reproduction guide](https://github.com/mrTSB/stop-repair-or-retry/blob/abc-runtime-2026-11-25/results/reproduction/README.md). The large upstream observer weights, tokenizers and dependencies remain in that runtime archive; they are not duplicated here. Copy the supplied extension sources into its `runs/extensions/` directory. Original sealed receipts retain absolute producer/local paths, so use the release's `portable.py`/`run.py` path-mapping adapter for filesystem relocation instead of editing sealed inputs. Local operational launcher scripts likewise retain their historical paths and are evidence, not a turnkey launch command for a different machine.

This evaluates A and B from the latest frozen recipes and the current [accuracy-first C checkpoint](../c-hyperparameter-tuning/2026-11-27-accuracy-first/REPORT.md), which had 178/256 development accuracy. It is distinct from the older release C checkpoint with 177/256 development accuracy. All selections were frozen before held-out inference.

The now-published test labels and outcomes must not be treated as a fresh untouched holdout for future tuning. Further test-informed changes require a separate untouched evaluation set. Exact ID/normalized-text overlap checks passed against archived train/dev and observer-training inputs; semantic near-duplicates and foundation-model pretraining exposure were not audited.
