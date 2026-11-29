# Frozen A/B/C held-out results — November 27, 2026

All **1,024 reserved questions** were evaluated with all three frozen policies: **3,072 outcomes**, with **no exclusions**. Reference answers were opened only after complete collection and the full blinded paid-prefix replay audit. No test-driven fitting, calibration, checkpoint selection or architecture changes were performed.

| Method | Correct | Accuracy (95% Wilson CI) | Mean compute | Mean solver calls | Mean logical reviews |
|---|---:|---:|---:|---:|---:|
| A | 575/1024 | 56.15% (53.10–59.16%) | 1085.39 | 2.158 | 0.000 |
| B | 696/1024 | 67.97% (65.05–70.75%) | 3883.13 | 1.968 | 1.000 |
| C | 674/1024 | 65.82% (62.86–68.66%) | 3148.44 | 2.065 | 0.671 |

![Held-out comparison](graded/comparison.png)

## Paired comparisons

Differences use the same questions for both policies. The 95% intervals below use 5,000 paired bootstrap draws stratified by subject, with the seed fixed before test inference.

- **B minus A:** +11.82 percentage points (95% CI +9.28 to +14.36); discordant outcomes 157 versus 36. Compute saved by the left method relative to the right: -257.76%.

- **C minus A:** +9.67 percentage points (95% CI +7.23 to +12.11); discordant outcomes 137 versus 38. Compute saved by the left method relative to the right: -190.08%.

- **C minus B:** -2.15 percentage points (95% CI -3.52 to -0.78); discordant outcomes 18 versus 40. Compute saved by the left method relative to the right: 18.92%.

## By subject

| Subject | Questions | A correct | B correct | C correct |
|---|---:|---:|---:|---:|
| Math | 512 | 451 | 487 | 473 |
| Chemistry | 256 | 56 | 98 | 97 |
| Physics | 256 | 68 | 111 | 104 |

![By-subject comparison](graded/by-subject.png)

## Development context and limits

The frozen development results were A153/256, B179/256 and C178/256. That development panel was repeatedly reused for tuning; its scores are selection results. This reserved panel supplies the separate evaluation of those exact current selections. The requested comparison does not assert that older upstream promotion thresholds were met.

Reserved from current training and development; exact overlap checked against earlier local evaluation. Semantic duplication and pretraining exposure are not measured.

A public-field provenance audit found zero shared IDs or normalized question stems against all 60 archived train/dev question files (49 distinct file hashes), the legacy encoder's 22,100 training examples from 1,472 questions, and the science observer's 1,440 auxiliary training plus 160 calibration questions. The science recipe's protected-test hash matches this exact reserved panel. These counts describe separate training stages and are not added into a unique-total claim. This evaluation reused the frozen weights. The checks did not decode test labels; semantic near-duplicates and foundation-model pretraining exposure remain unaudited.

5000 paired question draws stratified by subject, fixed seed2026112701; one generation per request, no refit or regeneration uncertainty.

Confidence intervals describe variation across questions for these fixed policies and collected generations. They do not establish a universal ranking, cover new sampling seeds, or account for model refitting. Subject subgroup comparisons are descriptive.

## Compute and reproducibility

(4*solver_tokens + 3*reviewer_tokens + measured_encoder_parameter_token_work)/3.09; total_parameter_compute substitutes35 for reviewer3. Per-policy bills retain shared requests; physical paid requests are deduplicated.

Logical per-policy compute is distinct from the actual shared Modal bill. Each controller pays for its own observed solver, reviewer and encoder information, even if physical results were reused. Repeated requests for the same encoder/input at the same observation step are charged once within each policy, following the frozen auditor. This is a logical cost surrogate; physical execution can include redundant forwards and cache reuse. Offline fitting and training costs are excluded from these inference proxies. Actual charges and stopped-app receipts are recorded separately after collection.

Preparation passed all 17,904 local-runtime input checksums, 768 development paid-prefix/cost checks, all 384 development Complete-action acquisition checks, and three fresh CPU encoder comparisons. The prospective runner preserved original policy code, tokenizer/observer recipes, inference model digests, prompts, parsing, token caps and accounting. Fresh CPU logits matched cached development values within 0.0001 tolerance, with exact token-slot counts. See `README.md`, `protocol.json`, `collection/complete.json`, and `graded/complete.json` for the evidence chain.

The first worker was interrupted after122 complete questions to correct CPU/memory spending limits. Collection resumed with hard resource limits and the user-approved $15 total cap. Completed raw responses and decisions were preserved byte-for-byte; only missing requests were acquired. The GPU model, inference models, prompts, token limits, question panel, policies and grading rules remained fixed. See `budget-amendment.json` for resource limits, preserved-prefix hashes and approval scope.

A later DNS interruption occurred after 568 complete questions. All durable responses and decisions were retained. One restart failed before inference because macOS-offloaded runtime files were unreadable; all 1,139 affected inputs were restored to their original SHA-256 hashes from the archives. Collection resumed without changing policies, inference contracts or completed responses. An interrupted request without a durable response may have required another transport attempt. See `transport-resume.json`, `runtime-resume.json`, and `runtime-restoration-resume.json`.

A second local-client disconnection occurred at 963 complete questions. That app stopped, all archived inputs reverified, and only missing work resumed under the same $15 total cap. The final continuation used a process-scoped idle-sleep prevention wrapper. See `final-transport-resume.json` for preserved-prefix hashes and the remaining budget.

Detailed machine-readable results: `graded/summary.json`, `graded/per-question.json`, and `graded/comparison.csv`. Raw responses and ungraded decisions remain in `collection/`; all archived inputs remain separate and intact.

## Actual cloud usage and completion

Reported total task usage: **$10.54**, including $0.49165353 of prior task activity, below the approved $15 total cap. The evaluation cloud app is stopped with zero tasks; the latest app listing contains no evaluation app. These are provider-reported charges, not a final invoice. See `final-cost.json`, `billing-final.json`, and stopped-app receipts.

The local replay audit completed successfully after the grading monitor timed out. The finalizer was rerun against that completed receipt and verified all 17,904 archived files plus frozen source and saved-prefix hashes before opening references. No additional inference or tuning occurred.
