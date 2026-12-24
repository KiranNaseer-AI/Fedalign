r"""
make_tables.py -- generate the appendix LaTeX tables from results.jsonl.

Run from the repository root:
    python reproduce/make_tables.py
Writes .tex fragments into tables/, which you paste into the appendix or
\input directly.

Nothing here is transcribed by hand. Every number traces to the run log, so the
appendix cannot drift from the data.
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats as sps

DRIVE = os.environ.get("FEDALIGN_DIR", ".")
OUT = "tables"
os.makedirs(OUT, exist_ok=True)

METRICS = {"P3": "clientclass_f1", "P1": "local_macro_f1", "P2": "global_bal_acc"}
NICE = {"agnews": "AG News", "sent140": "Sentiment140", "pubmed": "PubMed",
        "roberta": "RoBERTa", "bertweet": "BERTweet", "pubmedbert": "PubMedBERT",
        "distilbert": "DistilBERT", "textcnn": "TextCNN"}
ALGO = {"fedavg": "FedAvg", "fedprox": "FedProx", "ffa_lora": "FFA-LoRA",
        "ditto": "Ditto", "local_only": "Local only", "fedavgw": "FedAvgW"}
DIAGONAL = [("agnews", "roberta"), ("sent140", "bertweet"), ("pubmed", "pubmedbert")]
GRID = [(d, b) for d in ["agnews", "sent140", "pubmed"]
        for b in ["roberta", "bertweet", "pubmedbert"]]


def load():
    rows = []
    for line in open(f"{DRIVE}/results.jsonl"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        r.pop("per_client", None)
        r.pop("probe", None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df["tag"] = df.tag.fillna("")
    mf = pd.read_csv(f"{DRIVE}/manifest.csv")
    return df, set(mf.run_id)


DF, VALID = load()


def finals(metric):
    col = f"{metric}__min"
    f = DF[DF[col].notna()].sort_values("round").groupby("run_id", as_index=False).last()
    return f[f.run_id.isin(VALID)]


def eff(d, b, metric="clientclass_f1", algo="fedavg", tag="", alpha=0.1, minn=2):
    """Paired effect against the TextCNN baseline at the same tag and alpha."""
    col = f"{metric}__min"
    f = finals(metric)
    s = f[(f.alpha == alpha) & (f.algo == algo) & (f.tag == tag)]
    s = s.sort_values("round").drop_duplicates(["dataset", "model", "seed"], keep="last")
    fm = s[(s.dataset == d) & (s.model == b)].set_index("seed")[col]
    ct = tag if tag in ("mstep", "fullsize", "K50") else ""
    c = f[(f.alpha == alpha) & (f.algo == "fedavg") & (f.tag == ct)]
    c = c.sort_values("round").drop_duplicates(["dataset", "model", "seed"], keep="last")
    cnn = c[(c.dataset == d) & (c.model == "textcnn")].set_index("seed")[col]
    k = sorted(set(fm.index) & set(cnn.index))
    if len(k) < minn:
        return None
    x = (fm.loc[k] - cnn.loc[k]).values
    rng = np.random.default_rng(0)
    bt = x[rng.integers(0, x.size, (10000, x.size))].mean(axis=1)
    p = float(sps.ttest_rel(fm.loc[k], cnn.loc[k])[1]) if len(k) > 1 else float("nan")
    return {"n": len(k), "e": x.mean(), "sd": x.std(ddof=1) if len(k) > 1 else 0.0,
            "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5), "p": p,
            "fm": fm.loc[k].mean(), "cnn": cnn.loc[k].mean()}


def absolute(d, b, metric="clientclass_f1", algo="fedavg", tag="", alpha=0.1, agg="min"):
    """Absolute worst-client score, for conditions where a paired effect is not valid."""
    col = f"{metric}__{agg}"
    f = DF[DF[col].notna()].sort_values("round").groupby("run_id", as_index=False).last()
    f = f[f.run_id.isin(VALID)]
    s = f[(f.alpha == alpha) & (f.algo == algo) & (f.tag == tag)]
    s = s.sort_values("round").drop_duplicates(["dataset", "model", "seed"], keep="last")
    v = s[(s.dataset == d) & (s.model == b)][col].values
    return None if v.size == 0 else {"n": v.size, "mean": v.mean(),
                                     "sd": v.std(ddof=1) if v.size > 1 else 0.0}


def fmt(v, nd=3, sign=True):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def wrap(body, caption, label, cols):
    return (f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n\\small\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
            f"{body}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


# ---- A1: all nine cells, all three metrics ---------------------------------
lines = ["Dataset & Backbone & \\multicolumn{2}{c}{P3} & \\multicolumn{2}{c}{P1} & "
         "\\multicolumn{2}{c}{P2} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
         " &  & Effect & $p$ & Effect & $p$ & Effect & $p$ \\\\\n\\midrule\n"]
for d, b in GRID:
    cells = [eff(d, b, metric=m, minn=3) for m in METRICS.values()]
    row = f"{NICE[d]} & {NICE[b]}"
    for c in cells:
        if c:
            pv = '$<0.001$' if c['p'] < 0.001 else f'{c["p"]:.3f}'
            row += f' & {fmt(c["e"])} & {pv}'
        else:
            row += ' & -- & --'
    lines.append(row + " \\\\\n")
open(f"{OUT}/A1_all_metrics.tex", "w").write(wrap(
    "".join(lines),
    "Worst-client effect against the TextCNN baseline at $\\alpha = 0.1$ under all "
    "three per-client metrics. Five partitions per cell, paired differences.",
    "tab:A1", "llrrrrrr"))

# ---- A2: all algorithms on the domain-matched cells -------------------------
algos = ["fedavg", "fedprox", "ffa_lora", "ditto", "local_only"]
lines = ["Algorithm & " + " & ".join(f"{NICE[d]}" for d, _ in DIAGONAL) + " \\\\\n\\midrule\n"]
for a in algos:
    row = ALGO[a]
    for d, b in DIAGONAL:
        c = eff(d, b, algo=a, minn=3)
        row += f" & {fmt(c['e'])}" if c else " & --"
    lines.append(row + " \\\\\n")
open(f"{OUT}/A2_algorithms.tex", "w").write(wrap(
    "".join(lines),
    "Worst-client effect (P3) by aggregation algorithm on the three domain-matched "
    "cells, $\\alpha = 0.1$, five partitions each.",
    "tab:A2", "l" + "r" * len(DIAGONAL)))

# ---- A3: alpha sweep --------------------------------------------------------
alphas = sorted(a for a in DF.alpha.unique() if a > 0)
lines = ["Cell & " + " & ".join(f"$\\alpha={a}$" for a in alphas) + " \\\\\n\\midrule\n"]
for d, b in DIAGONAL:
    row = f"{NICE[d]} $\\times$ {NICE[b]}"
    for a in alphas:
        c = eff(d, b, alpha=a, minn=3)
        row += f" & {fmt(c['e'])}" if c else " & --"
    lines.append(row + " \\\\\n")
open(f"{OUT}/A3_alpha.tex", "w").write(wrap(
    "".join(lines),
    "Worst-client effect (P3) across the Dirichlet concentration.",
    "tab:A3", "l" + "r" * len(alphas)))

# ---- B1: ablations, with the seed count on every row ------------------------
ABL = [("rank4", "agnews", "roberta", "fedavg", "LoRA rank 4"),
       ("rank16", "agnews", "roberta", "fedavg", "LoRA rank 16"),
       ("continuity", "agnews", "distilbert", "fedavg", "DistilBERT (held out)"),
       ("beta0.1", "agnews", "distilbert", "fedavgw", "FedAvgW $\\beta=0.1$"),
       ("beta0.5", "agnews", "distilbert", "fedavgw", "FedAvgW $\\beta=0.5$"),
       ("mstep", "agnews", "roberta", "fedavg", "Matched gradient steps"),
       ("mstep", "sent140", "bertweet", "fedavg", "Matched gradient steps"),
       ("mstep", "pubmed", "pubmedbert", "fedavg", "Matched gradient steps"),
       ("fullsize", "agnews", "roberta", "fedavg", "120k training examples")]
lines = ["Condition & Cell & Effect & $n$ seeds \\\\\n\\midrule\n"]
for tag, d, b, a, lab in ABL:
    c = eff(d, b, algo=a, tag=tag, minn=2)
    if c:
        lines.append(f"{lab} & {NICE[d]} $\\times$ {NICE[b]} & {fmt(c['e'])} & {c['n']} \\\\\n")
base = eff("agnews", "roberta", minn=3)
if base:
    lines.append(f"\\midrule\nReference (main grid) & AG News $\\times$ RoBERTa & "
                 f"{fmt(base['e'])} & {base['n']} \\\\\n")
open(f"{OUT}/B1_ablations.tex", "w").write(wrap(
    "".join(lines),
    "Ablations and controls. Conditions with fewer than five partitions are "
    "directional and are not used to support any claim in the main text.",
    "tab:B1", "llrr"))

# ---- B2: K = 50, paired against the matched K = 50 TextCNN baseline ---------
lines = ["Condition & Worst-client P3 effect & $p$ & $n$ seeds \\\\\n\\midrule\n"]
for lab, tag in [("$K=10$ (main grid)", ""), ("$K=50$", "K50")]:
    c = eff("agnews", "roberta", tag=tag, minn=3)
    if c:
        pv = f"{c['p']:.4f}" if c["p"] < 0.001 else f"{c['p']:.3f}"
        lines.append(f"{lab} & {fmt(c['e'])} & {pv} & {c['n']} \\\\\n")
open(f"{OUT}/B2_k50.tex", "w").write(wrap(
    "".join(lines),
    "Client-count check, paired against the matched-baseline design used throughout "
    "this paper (K=50 effects use the K=50 TextCNN baseline).",
    "tab:B2", "lrrr"))

print("written:")
for f in sorted(os.listdir(OUT)):
    print(f"  {OUT}/{f}")
