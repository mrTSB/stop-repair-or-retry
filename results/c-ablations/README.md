# C ablations on the held-out test set

Each ablation changes exactly one component of Gia's frozen C (this branch's base, commit 8b01b80; 178/256 dev, 674/1024 test) and keeps everything else fixed: models, weights, settings, prompts, budgets and billing. All variants run on the same 1,024 test questions and reuse the cached test responses. Any 4B continuation a variant needed that no frozen policy had collected was generated with the same frozen 4B solver. That came to 765 new 4B calls, and no new 35B reviews were needed. Before ablating, the frozen C replay reproduced all 1,024 of Gia's decisions and her 674 grading.

The test labels are public, so these are analyses of a frozen model, not a basis for selecting a new C. CIs come from a 5,000-draw subject-stratified paired bootstrap (seed 2026112701) and are per comparison, with no multiple-comparison correction. The full write-up with per-subject tables and takeaways is `CS238_C_ablations_all.pdf`.

## Results (test, n = 1,024; full C = 674 correct, mean compute 3,148, review rate 0.67)

| Ablation | Correct | Compute vs C | Δ acc vs C, pp [95% CI] | Fixed / broke |
|---|---:|---:|---|---|
| Raw reviewer verdict (`review0` twins) | 669 | −2.3% | −0.49 [−1.07, +0.10] | +2 / −7 |
| Flat root belief (training prior) | 706 | +26.8% | +3.12 [+1.95, +4.30] | +36 / −4 |
| One expert everywhere: math | 683 | | +0.88 [+0.20, +1.56] | |
| One expert everywhere: chemistry | 696 | +18.1% | +2.15 [+1.17, +3.12] | |
| One expert everywhere: physics | 654 | −18.7% | −1.95 [−3.12, −0.88] | |
| Single physics model, smooth8 or smooth32 (physics only, n = 256) | 104 / 104 | ≈0 | ±0 (ensemble: 104) | |
| Always review | 703 | +26.2% | +2.83 [+1.86, +3.91] | +30 / −1 |
| Never review | 555 | −61.9% | −11.62 [−13.77, −9.47] | +17 / −136 |
| Random gate, budget-matched (mean of 10 seeds) | 675.0 (668–681) | +4.3% | +0.10 | |
| Uncertainty-only gate, budget-matched | 684 | +0.9% | +0.98 [−0.10, +2.05] | +22 / −12 |
| Uncertainty + question gate, budget-matched | 674 | +0.6% | 0.00 [−1.27, +1.17] | +21 / −21 |

Exact values for every row, including the blank cells above, are in the summary JSON files.

## Method notes

- **Component ablations** (`component/`, `always-review/`, `never-review/`) are full replays of the modified C through the paid-prefix auditor (`ablate.py`), graded by `grade_abl.py` against the protocol-checked test references.
- **Gate ablations** (`gates/`) change only the review decision. Each test outcome is C's audited always-review or never-review branch for that question. Rebuilding C from its own decisions this way reproduces 674 and its compute exactly (asserted in `gates.py`). Gates review the same fraction of dev questions per subject as C. The learned gates are an L2 logistic regression (C = 1, balanced classes, standardized), trained on train to predict that the review helps (the reviewed branch is right and the no-review branch is wrong). Inputs are the root belief and solver confidence, plus 32 PCA components of a frozen DeBERTa question embedding for the "+ question" gate.
- **Limitation:** the archived banks lack C's continuations for 135 of the 512 train questions, so the learned gates were trained on 377 questions with only 30 positives.

## Files

- `component/`, `always-review/`, `never-review/`: `ablation-summary.json` (overall, per-subject and bootstrap vs C), `ablation-per-question.json`, `grade.txt`, `run-summary.json` (new 4B calls per variant)
- `decisions/<variant>.jsonl.gz`: per-question decisions and paths for every variant
- `new-responses/`: only the records added beyond Gia's collection (765 raw 4B generations plus their plain/strong views)
- `gates/gate-results.json`: gate results; `gates/data/`: per-question features, branches and embeddings for train, dev and test
- Code: `experiments/c-ablations/`. `ablate.py` holds the variants, run inside the runtime archive via `scripts/reproduction/run.py`. `bench.py` and `gpu_app.py` are the Modal CPU workbench and 4B-only GPU server. `jobs/*.sh` are the exact job scripts. `gates.py <gates/data> <out>` builds the gate results, and `make_pdf2.py results/c-ablations <out.pdf>` rebuilds the PDF.
