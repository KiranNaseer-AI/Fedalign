# FedAlign

Code, run records and analysis scripts for:

> Naseer, K.; Azhar, S.; Shoaib, U.; Mahmood, H.; Awais, M. **Does Perplexity Predict Protection? Backbone Selection for Worst-Client Fairness in Federated Parameter-Efficient Fine-Tuning.** *Electronics* **2026**, 15(21), 4956. https://doi.org/10.3390/electronics15214956

The study asks whether the masked-language-model perplexity of a pretrained backbone on a task's text predicts how much federated LoRA fine-tuning helps (or fails to help) the worst-served client under extreme label skew. It crosses three text datasets (AG News, Sentiment140, PubMed 200k RCT) with three capacity-matched backbones (RoBERTa, BERTweet, PubMedBERT) and compares each against a TextCNN baseline.

## Contents

| Path | What it is |
|---|---|
| `fedalign/` | The package: partitioning, models, federated algorithms, metrics, statistics, analysis, and the perplexity scorer (`align.py`) |
| `alignment_table7.json` | A-priori per-word perplexity, alignment scores and signed predictions, recorded before the reported grid was run |
| `manifest.csv` | Every run, with status and full configuration. Rows reconstructed from the log are flagged in the `provenance` column |
| `results.jsonl` | Append-only result log, one record per evaluated round |
| `deviations.md` | Departures from the frozen protocol, with dates. Includes the clarifications added on 2026-09-28 during peer review |
| `reproduce/` | Scripts that regenerate the figures and appendix tables from `results.jsonl`, and the two checks reported in the appendix |

## Reproducing the analysis

Python 3.10+ with `numpy`, `pandas`, `scipy` and `matplotlib`. From the repository root:

```
python reproduce/make_figures.py   # Figures 1-7, written to figures/
python reproduce/make_tables.py    # appendix tables A1, A2, A3, B1 and B2, written to tables/ (they match the paper)
```

Both scripts read `results.jsonl` and `manifest.csv` and stop with an error if either is missing. Every effect size is recomputed from the log. `make_figures.py` prints the Figure 1 correlation (Spearman rho = -0.867, p = 0.0025 on the nine cells).

Other appendix checks (need a GPU and the Hugging Face models and datasets):

- `reproduce/standard_pll_check.py`: re-scores every backbone with the standard one-token-at-a-time pseudo-log-likelihood (Salazar et al., 2020) for the comparison in the appendix.
- `reproduce/time_original_method.py`: times the random-mask scorer used in the paper.

Training runs use the code in `fedalign/`; the run configuration of every reported run is in `manifest.csv`.

## Scope of this release

Every result reported in the paper comes from the runs marked `done` in `manifest.csv`. `fedalign/confirm.py`, the `fedavg_wscale` aggregation rule and the four additional backbones in `fedalign/core.py` belong to a confirmatory replication in progress and support no claim in the paper.

The repository began as a single snapshot (2026-08-14). On 2026-12-24 the result log and manifest were replaced by the live files, which add 14 appendix control runs completed after the snapshot (LoRA rank 4 and 16, and K = 50); see the last entry of `deviations.md`. `manifest.csv` lists 327 completed runs. Its `deferred` rows are the confirmatory replication in progress and support no claim in the paper.

## Citation

See `CITATION.cff`.
