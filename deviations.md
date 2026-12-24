# Deviations from the frozen protocol

Protocol frozen: 2026-07-29

Every departure below was decided BEFORE any federated run existed.

| Date | Deviation | Justification |
|---|---|---|
| 2026-07-29 | Grid backbones changed from {DistilBERT, BERTweet, PubMedBERT} to {RoBERTa-base, BERTweet, PubMedBERT}; DistilBERT demoted to appendix continuity runs. | DistilBERT is 6 layers / 66M against 12 layers / ~110-125M for the other two, so pretraining domain would have been confounded with model capacity across the grid. All three backbones are now base-scale and trained from scratch on a domain corpus, leaving domain as the only systematic difference. |
| 2026-07-29 | Tertiary alignment measure changed from embedding-centroid distance to subword fertility + vocabulary coverage, both reported descriptively rather than blended in. | Centroid distance requires a pretraining-corpus sample, unavailable for BERTweet and PubMedBERT. Coverage is ~1.000 in every cell and fertility varies under 5% within a backbone, so z-scoring them gave noise the same weight as a 300x perplexity range. |
| 2026-07-29 | Alignment score is the TWO-WAY-centred (backbone x dataset) interaction in log per-word perplexity, not a within-backbone z-score composite. | Token perplexity is not comparable across tokenizers (fixed by per-word conversion). Centring on the backbone axis alone removes model capacity but leaves corpus difficulty: Sentiment140 is the hardest corpus for EVERY backbone, so each backbone appeared best-aligned to the easiest corpus. Two-way centring isolates the interaction, which is the definition of domain alignment. |
| 2026-07-29 | The diagonal calibration result in Section 4.1 is NOT reported as evidence for H1. | The normalisation was chosen after inspecting the alignment matrix. It validates the instrument, not the hypothesis. H1 is tested only by the pre-registered endpoints: sign agreement at gate G1 and Spearman rho >= 0.6 at gate G2, both computed from federated results that did not exist when the normalisation was fixed. |
| 2026-07-29 | Primary endpoint changed from client-local macro-F1 (P1) to client-class macro-F1 on the global test set (P3). P1 retained and co-reported as deployment utility. | P1 is maximised by a constant local-prior predictor when a client holds a single class, since precision is 1 by construction on a single-class test split, so it rewards collapse under extreme skew. P3 scores on the full global test set where out-of-class false positives are punished. All three metrics are logged every round, so either choice is recomputable from results.jsonl without re-running anything. |
| 2026-07-29 | Appendix controls (full-size, K=50, natural partition, LoRA rank) moved from DistilBERT to RoBERTa-base. | A control run on a backbone absent from the main grid controls for nothing. FedAvgW and the DistilBERT alpha runs stay on DistilBERT because their purpose is explicit continuity with the accepted paper. |
| 2026-07-29 | Scope reduced to fit the measured compute budget: alpha sweep cut to one extra level on diagonal cells, SCAFFOLD and q-FedAvg dropped, method candidates on the diagonal only, appendix at 2 seeds, 30 rounds instead of 40. | Measured cost on a T4 exceeded the available Pro+ allocation. Cuts were chosen to protect the 3x3 grid, 5 seeds throughout, the 10-seed primary endpoint, and the matched-capacity backbone set - i.e. everything that carries a claim. |

| 2026-08-02 | G2 evaluated at n=9: rho=0.617, p=0.0769. Pre-registered criterion (protocol section 8: rho>=0.6 AND p<0.05) NOT met; H1 as specified is not supported. | The section 10 gate table lists only rho>=0.6; the stricter section 8 criterion is treated as binding. Primary discordant cell is PubMed x RoBERTa (predicted harmful, observed +0.140, Holm p=0.037), whose absolute per-word perplexity on PubMed (44.9) is second-lowest in the grid. |
| 2026-08-02 | H2b (representational hypothesis) falsified. Local-only worst-client effects are large and negative in all 5 cells (Cliff's delta = -1.00 throughout); diagonal-vs-corner contrast -0.096. | Alignment confers no worst-client advantage absent aggregation. Neither adapter interference (H2) nor frozen-representation transfer (H2b) explains the effect. Phase 2 candidates A/B/C are cancelled: all three defend against interference that is not occurring. |
| 2026-08-02 | EXPLORATORY: within each dataset, backbone ordering by RAW per-word perplexity matches worst-client effect ordering in 3/3 datasets (p~0.005); across 9 cells rho=0.867. NOT adopted as confirmatory. | Raw perplexity is confounded with dataset difficulty via baseline headroom, which is why the predictor was two-way centred. Recorded as exploratory and tested out-of-sample below. |
| 2026-08-02 | PRE-REGISTERED out-of-sample predictions, committed before the corresponding runs execute: (1) DistilBERT x AG News (per-word PPL 76.6) effect will fall between +0.017 and +0.111; (2) the within-dataset perplexity ordering will hold for at least 3 of 4 non-FedAvg algorithms at p40; (3) effect magnitude will increase at alpha=0.05 relative to alpha=0.1. | Converts the exploratory perplexity finding into a falsifiable claim testable on runs already in the manifest. |

| 2026-08-03 | G2 evaluated at n=9: rho=0.617, p=0.0769. Pre-registered criterion (protocol section 8: rho>=0.6 AND p<0.05) NOT met; H1 as specified is not supported. | The section 10 gate table lists only rho>=0.6; the stricter section 8 criterion is treated as binding. Primary discordant cell is PubMed x RoBERTa (predicted harmful, observed +0.140, Holm p=0.037), whose absolute per-word perplexity on PubMed (44.9) is second-lowest in the grid. |
| 2026-08-03 | H2b (representational hypothesis) falsified. Local-only worst-client effects are large and negative in all 5 cells (Cliff's delta = -1.00 throughout); diagonal-vs-corner contrast -0.096. | Alignment confers no worst-client advantage absent aggregation. Neither adapter interference (H2) nor frozen-representation transfer (H2b) explains the effect. Phase 2 candidates A/B/C are cancelled: all three defend against interference that is not occurring. |
| 2026-08-03 | EXPLORATORY: within each dataset, backbone ordering by RAW per-word perplexity matches worst-client effect ordering in 3/3 datasets (p~0.005); across 9 cells rho=0.867. NOT adopted as confirmatory. | Raw perplexity is confounded with dataset difficulty via baseline headroom, which is why the predictor was two-way centred. Recorded as exploratory and tested out-of-sample below. |
| 2026-08-03 | PRE-REGISTERED out-of-sample predictions, committed before the corresponding runs execute: (1) DistilBERT x AG News (per-word PPL 76.6) effect will fall between +0.017 and +0.111; (2) the within-dataset perplexity ordering will hold for at least 3 of 4 non-FedAvg algorithms at p40; (3) effect magnitude will increase at alpha=0.05 relative to alpha=0.1. | Converts the exploratory perplexity finding into a falsifiable claim testable on runs already in the manifest. |

| 2026-08-04 | G2 evaluated at n=9: rho=0.617, p=0.0769. Pre-registered criterion (protocol section 8: rho>=0.6 AND p<0.05) NOT met; H1 as specified is not supported. | The section 10 gate table lists only rho>=0.6; the stricter section 8 criterion is treated as binding. Primary discordant cell is PubMed x RoBERTa (predicted harmful, observed +0.140, Holm p=0.037), whose absolute per-word perplexity on PubMed (44.9) is second-lowest in the grid. |
| 2026-08-04 | H2b (representational hypothesis) falsified. Local-only worst-client effects are large and negative in all 5 cells (Cliff's delta = -1.00 throughout); diagonal-vs-corner contrast -0.096. | Alignment confers no worst-client advantage absent aggregation. Neither adapter interference (H2) nor frozen-representation transfer (H2b) explains the effect. Phase 2 candidates A/B/C are cancelled: all three defend against interference that is not occurring. |
| 2026-08-04 | EXPLORATORY: within each dataset, backbone ordering by RAW per-word perplexity matches worst-client effect ordering in 3/3 datasets (p~0.005); across 9 cells rho=0.867. NOT adopted as confirmatory. | Raw perplexity is confounded with dataset difficulty via baseline headroom, which is why the predictor was two-way centred. Recorded as exploratory and tested out-of-sample below. |
| 2026-08-04 | PRE-REGISTERED out-of-sample predictions, committed before the corresponding runs execute: (1) DistilBERT x AG News (per-word PPL 76.6) effect will fall between +0.017 and +0.111; (2) the within-dataset perplexity ordering will hold for at least 3 of 4 non-FedAvg algorithms at p40; (3) effect magnitude will increase at alpha=0.05 relative to alpha=0.1. | Converts the exploratory perplexity finding into a falsifiable claim testable on runs already in the manifest. |
| 2026-08-14 | The run manifest was regenerated in error during a maintenance session, resetting every run status. Statuses were restored by matching run identifiers against the append-only result log; duplicate (run_id, round) records were removed keeping the first occurrence, with the original log retained as a timestamped backup; and rows for completed runs that the current manifest builder no longer reproduces were reconstructed from the log and flagged in a `provenance` column. Rows for a Phase-2 method block that was never executed and supports no claim were marked cancelled. | No result value was created, altered or deleted. Every effect in the manuscript regenerates from the restored manifest and the result log: the nine grid cells reproduce to three decimal places. Run identity is a hash of the full configuration, so restoration is exact rather than inferred. |

2026-09-28 — Clarifications added during peer review (no result was changed)

Round count. The frozen protocol document specifies 60 rounds. The code default is 40
(`fedalign/core.py` line 125, `fedalign/runner.py` line 66), and the two superseded TextCNN runs
(AG News, seeds 0 and 1; 40 and 33 rounds) used it. All 313 reported runs used 30 rounds. The
2026-07-29 entry "30 rounds instead of 40" refers to the code default.
Wording of the 2026-07-29 header. "Decided BEFORE any federated run existed" is inaccurate as
written. The result log begins with four records that are not reported: two timing benchmarks
(seed 99, 4 rounds) and the two 40-round TextCNN runs above, 0.26 compute-hours in total, all
excluded from analysis by run identifier. The accurate statement is: decided before the reported
grid was run, according to this log. No independent timestamp exists for the start of the grid.
Duplicated entries. The entries dated 2026-08-02, 2026-08-03 and 2026-08-04 appear three times
each in this file. This is a logging error; the content is identical.
Predictions of 2026-08-02. Prediction 1 (DistilBERT interval) is evaluated in the paper.
Prediction 2 (perplexity ordering holds under other aggregation algorithms) cannot be evaluated:
Ditto, FedProx and FFA-LoRA were run on one backbone per dataset. Prediction 3 (larger effect at
alpha = 0.05) cannot be evaluated: no alpha = 0.05 runs were completed.
File-creation times in project storage (UTC). result log 2026-07-28 13:02;
`alignment_table7.json` 2026-07-29 10:00; `deviations.md` 2026-07-29 10:03.
The public repository is a single snapshot committed on 2026-08-14.

2026-12-24 - Log and manifest brought up to date with the live project files (no result was changed)

The public snapshot of 2026-08-14 predated the completion of the appendix control runs. The result log
and manifest in this repository are now the live files (log last modified 2026-08-18 12:59 UTC):
14 runs were added, all marked done: LoRA rank 4 (seeds 2-4), LoRA rank 16 (seeds 2-4), and the K = 50
condition (RoBERTa seeds 2-4 and the five K = 50 TextCNN baseline runs). With them, rank 4, rank 16 and K = 50
each have seeds 0-4, as reported in Appendix Tables B1 and B2 of the paper. The manifest therefore lists
327 completed runs: the 313 of the snapshot plus these 14. The published paper states 313 completed runs;
the correct total is 327, and the 14 additional runs are the appendix controls named above. No record present
in the 2026-08-14 snapshot differs from the live log (checked record by record), and every effect in the main
text and Appendix Tables A1-A3, B1 and B2 regenerates from the files here with reproduce/make_tables.py.
The manifest also lists 90 deferred runs of the confirmatory replication in progress (unexecuted or not
completed); they support no claim in the paper.
Log integrity. The log is append-only and was not edited. It contains two truncated records (lines 9502 and
9586, interrupted writes) that the analysis scripts skip, and four round records of
agnews_roberta_fedavg_a0.1_s2_epochs_rank4_83e7ead802 (rounds 6-9) written twice after a resumed session;
the scripts keep the last record per run and round.
