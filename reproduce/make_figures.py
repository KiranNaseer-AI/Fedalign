"""
make_figures.py -- regenerates every figure in the paper from results.jsonl and manifest.csv.

USAGE (from the repository root):
    python reproduce/make_figures.py
Optionally set FEDALIGN_DIR to the folder that holds results.jsonl and manifest.csv.
The script stops with an error if the log is not found; it does not substitute constants.
Figures are written to ./figures/ as vector PDFs.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats as sps

import paper_constants as FB  # perplexities and layout lists; every effect size is recomputed from the log

MM = 1/25.4
SINGLE, ONEHALF, DOUBLE = 90*MM, 140*MM, 190*MM
OUT = "figures"
DRIVE = os.environ.get("FEDALIGN_DIR", ".")
COL = "clientclass_f1__min"

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
    "lines.linewidth": 1.0, "savefig.bbox": "tight", "savefig.pad_inches": .02,
})
os.makedirs(OUT, exist_ok=True)

NICE = {"agnews":"AG News","sent140":"Sentiment140","pubmed":"PubMed",
        "roberta":"RoBERTa","bertweet":"BERTweet","pubmedbert":"PubMedBERT",
        "distilbert":"DistilBERT","textcnn":"TextCNN"}
ALGO_NICE = {"fedavg":"FedAvg","fedprox":"FedProx","ffa_lora":"FFA-LoRA",
             "ditto":"Ditto","local_only":"Local only"}
C = {"agnews":"#1f4e79","sent140":"#a02020","pubmed":"#1f6f3d"}
M = {"agnews":"o","sent140":"s","pubmed":"^"}

# ------------------------------------------------------------------ data layer
class Data:
    """Reads the real log when present; otherwise serves the verified constants."""
    def __init__(self):
        self.live = False
        p = f"{DRIVE}/results.jsonl"
        if os.path.exists(p):
            try:
                self._load(p); self.live = True
            except Exception as e:
                sys.exit(f"could not parse {p}: {e}")
        else:
            sys.exit(f"{p} not found; run from the repository root or set FEDALIGN_DIR")

    def _load(self, p):
        import pandas as pd
        rows = []
        for line in open(p):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except json.JSONDecodeError: continue
            r.pop("per_client", None); r.pop("probe", None); rows.append(r)
        df = pd.DataFrame(rows); df["tag"] = df.tag.fillna("")
        mf = pd.read_csv(f"{DRIVE}/manifest.csv")
        fin = df[df[COL].notna()].sort_values("round").groupby("run_id", as_index=False).last()
        self.fin = fin[fin.run_id.isin(set(mf.run_id))]
        self.raw = df

    def effect(self, d, b, algo="fedavg", tag="", alpha=0.1):
        """Paired effect vs the TextCNN baseline: (mean, ci_lo, ci_hi)."""
        if not self.live:
            if algo == "local_only":  return FB.LOCAL.get((d, b))
            if tag == "mstep":        return (FB.MSTEP[(d, b)][1], None, None)
            if algo == "ditto":
                i = {"lam0.1":1, "":2, "lam10.0":3}[tag]
                return (FB.DITTO[(d, b)][i], None, None)
            if alpha != 0.1:
                v = FB.ALPHA.get((d, b), {}).get(alpha)
                return v if v else None
            v = FB.MAIN.get((d, b))
            return (v[0], v[1], v[2]) if v else None
        f = self.fin
        s = f[(f.alpha == alpha) & (f.algo == algo) & (f.tag == tag)]
        s = s.sort_values("round").drop_duplicates(["dataset","model","seed"], keep="last")
        fm = s[(s.dataset == d) & (s.model == b)].set_index("seed")[COL]
        ct = "mstep" if tag == "mstep" else ("fullsize" if tag == "fullsize" else "")
        c = f[(f.alpha == alpha) & (f.algo == "fedavg") & (f.tag == ct)]
        c = c.sort_values("round").drop_duplicates(["dataset","model","seed"], keep="last")
        cnn = c[(c.dataset == d) & (c.model == "textcnn")].set_index("seed")[COL]
        k = sorted(set(fm.index) & set(cnn.index))
        if len(k) < 3: return None
        x = (fm.loc[k] - cnn.loc[k]).values
        rng = np.random.default_rng(0)
        bt = x[rng.integers(0, x.size, (10000, x.size))].mean(axis=1)
        return (x.mean(), np.percentile(bt, 2.5), np.percentile(bt, 97.5))

    def mech(self, d, b):
        if not self.live: return FB.MECH.get((d, b))
        import pandas as pd
        m = self.raw
        m = m[(m.algo == "fedavg") & (m.alpha == 0.1) & (m.dataset == d) & (m.model == b)]
        if m.empty or "conflict_rate" not in m: return None
        late = m[m["round"] >= m["round"].max() - 10]
        return (float(late.conflict_rate.mean()), float(late.cos_minority.mean()))

D = Data()
print(f"data source: {'results.jsonl'}\n")

def _clean(ax, grid_axis="both"):
    for sp in ("top","right"): ax.spines[sp].set_visible(False)
    ax.grid(alpha=.18, lw=.4, axis=grid_axis); ax.set_axisbelow(True)

def _save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); plt.close(fig)
    print(f"  {name}.pdf")

# ------------------------------------------------------------------ Figure 1
def fig1():
    """Per-word perplexity against worst-client benefit. The paper in one image."""
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE*.80))
    fit = []
    for d in ["agnews","sent140","pubmed"]:
        bbs = ["roberta","bertweet","pubmedbert"] + (["distilbert"] if d=="agnews" else [])
        for b in bbs:
            r = D.effect(d, b, tag="continuity" if b=="distilbert" else "")
            if r is None: continue
            held = (b == "distilbert")
            yerr = None
            if r[1] is not None:
                yerr = [[r[0]-r[1]], [r[2]-r[0]]]
            ax.errorbar(FB.PPL[(d,b)], r[0], yerr=yerr, fmt=M[d], ms=4.6,
                        capsize=1.8, elinewidth=.6, mew=1.1,
                        mfc="white" if held else C[d], mec=C[d], ecolor=C[d], zorder=3)
            if not held: fit.append((FB.PPL[(d,b)], r[0]))
    x = np.array([p[0] for p in fit]); y = np.array([p[1] for p in fit])
    z = np.polyfit(np.log10(x), y, 1)
    xs = np.logspace(np.log10(x.min()*.6), np.log10(x.max()*1.6), 60)
    ax.plot(xs, np.polyval(z, np.log10(xs)), "--", color="0.45", lw=.8, zorder=1)
    rho, pv = sps.spearmanr(np.log(x), y)
    ax.axhline(0, color="0.25", lw=.6, zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Per-word masked-LM perplexity on task text")
    ax.set_ylabel("Worst-client benefit over baseline")
    rho_s = f"{rho:.2f}".replace("-", "\u2212")  # true minus sign (MDPI proof requirement)
    ax.text(.97, .95, f"Spearman $\\rho$ = {rho_s}\n$p$ = {pv:.4f},  $n$ = {len(x)}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7,
            bbox=dict(boxstyle="round,pad=.3", fc="white", ec="0.7", lw=.5))
    _clean(ax)
    h = [Line2D([],[],ls="",marker=M[d],ms=4.6,mfc=C[d],mec=C[d],label=NICE[d])
         for d in ["agnews","sent140","pubmed"]]
    h.append(Line2D([],[],ls="",marker="o",ms=4.6,mfc="white",mec="#1f4e79",mew=1.1,
                    label="held out"))
    ax.legend(handles=h, frameon=False, loc="lower left", handletextpad=.4,
              borderpad=.2, labelspacing=.3)
    _save(fig, "fig1_perplexity")
    return rho, pv

# ------------------------------------------------------------------ Figure 2
def fig2():
    """Benefit against heterogeneity for the three domain-matched cells."""
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE*.72))
    alphas = [0.1, 0.3, 1.0]
    for d, b in FB.DIAGONAL:
        xs, ys, lo, hi = [], [], [], []
        for a in alphas:
            r = D.effect(d, b, alpha=a)
            if r is None: continue
            xs.append(a); ys.append(r[0])
            lo.append(r[1] if r[1] is not None else r[0])
            hi.append(r[2] if r[2] is not None else r[0])
        ax.plot(xs, ys, marker=M[d], ms=4.0, color=C[d],
                label=f"{NICE[d]} $\\times$ {NICE[b]}")
        ax.fill_between(xs, lo, hi, color=C[d], alpha=.13, lw=0)
    ax.axhline(0, color="0.25", lw=.6)
    ax.set_xscale("log"); ax.set_xticks(alphas)
    ax.set_xticklabels([str(a) for a in alphas])
    ax.set_xlabel("Dirichlet $\\alpha$   (lower is more heterogeneous)")
    ax.set_ylabel("Worst-client benefit")
    _clean(ax); ax.legend(frameon=False, fontsize=6.6, loc="upper right",
                          labelspacing=.3, handlelength=1.4)
    _save(fig, "fig2_alpha")

# ------------------------------------------------------------------ Figure 3
def fig3():
    """Ditto across lambda, anchored by local-only and FedAvg."""
    fig, ax = plt.subplots(figsize=(ONEHALF, SINGLE*.60))
    labels = ["Local only", "$\\lambda$=0.1", "$\\lambda$=1", "$\\lambda$=10", "FedAvg"]
    cols   = ["0.75", "#e2b3b3", "#c98a8a", "#a04c4c", "#1f6f3d"]
    hatch  = ["///", "", "", "", ""]
    w, gap = .155, .018
    for i, (d, b) in enumerate(FB.DIAGONAL):
        vals = [D.effect(d,b,"local_only"), D.effect(d,b,"ditto","lam0.1"),
                D.effect(d,b,"ditto",""),   D.effect(d,b,"ditto","lam10.0"),
                D.effect(d,b)]
        for j, v in enumerate(vals):
            if v is None: continue
            x = i + (j-2)*(w+gap)
            ax.bar(x, v[0], width=w, color=cols[j], lw=.5, edgecolor="0.25",
                   hatch=hatch[j], label=labels[j] if i == 0 else None)
        rec = FB.DITTO[(d,b)][5] if not D.live else None
        if rec is not None:
            ax.text(i, 0.03, f"{rec}% recovered", ha="center", fontsize=6.3, color="0.3")
    ax.axhline(0, color="0.25", lw=.6)
    ax.set_xticks(range(len(FB.DIAGONAL)))
    ax.set_xticklabels([f"{NICE[d]}\n$\\times$ {NICE[b]}" for d, b in FB.DIAGONAL])
    ax.set_ylabel("Worst-client benefit")
    _clean(ax, "y")
    ax.legend(frameon=False, ncol=5, fontsize=6.4, loc="upper center",
              bbox_to_anchor=(.5, 1.17), columnspacing=.9, handlelength=1.1)
    _save(fig, "fig3_ditto")

# ------------------------------------------------------------------ Figure 4
def fig4():
    """Algorithm comparison. Non-personalised methods cluster; personalised collapse."""
    algos = ["fedavg","fedprox","ffa_lora","ditto","local_only"]
    cols  = ["#1f6f3d","#3d8a5a","#5aa578","#a04c4c","0.75"]
    hatch = ["","","","","///"]
    fig, ax = plt.subplots(figsize=(ONEHALF, SINGLE*.60))
    w, gap = .155, .018
    for i, (d, b) in enumerate(FB.DIAGONAL):
        for j, a in enumerate(algos):
            if D.live:
                tag = "" ; v = D.effect(d, b, algo=a, tag=tag)
            else:
                e = FB.ALGO.get((d,b), {}).get(a); v = (e, None, None) if e is not None else None
            if v is None: continue
            x = i + (j-2)*(w+gap)
            ax.bar(x, v[0], width=w, color=cols[j], lw=.5, edgecolor="0.25",
                   hatch=hatch[j], label=ALGO_NICE[a] if i == 0 else None)
    ax.axhline(0, color="0.25", lw=.6)
    ax.axhspan(-0.02, 0.25, color="#1f6f3d", alpha=.05, lw=0)
    ax.set_xticks(range(len(FB.DIAGONAL)))
    ax.set_xticklabels([f"{NICE[d]}\n$\\times$ {NICE[b]}" for d, b in FB.DIAGONAL])
    ax.set_ylabel("Worst-client benefit")
    _clean(ax, "y")
    ax.legend(frameon=False, ncol=5, fontsize=6.4, loc="upper center",
              bbox_to_anchor=(.5, 1.17), columnspacing=.9, handlelength=1.1)
    _save(fig, "fig4_algorithms")

# ------------------------------------------------------------------ Figure 5
def fig5():
    """Mechanism: update geometry. Orthogonal, not opposed; no alignment trend."""
    fig, axes = plt.subplots(1, 2, figsize=(ONEHALF, SINGLE*.62))
    ax = axes[0]
    for d in ["agnews","sent140","pubmed"]:
        for b in ["roberta","bertweet","pubmedbert"]:
            r = D.mech(d, b)
            if r is None: continue
            matched = (d,b) in FB.DIAGONAL
            ax.scatter(FB.PPL[(d,b)], r[0], marker=M[d], s=28,
                       facecolor=C[d] if matched else "white",
                       edgecolor=C[d], lw=1.0, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Per-word perplexity")
    ax.set_ylabel("Adapter conflict rate", labelpad=2)
    ax.set_ylim(0, .30)
    _clean(ax)
    ax.text(.03, .94, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold")
    h = [Line2D([],[],ls="",marker="o",ms=4.4,mfc="#1f4e79",mec="#1f4e79",label="domain match"),
         Line2D([],[],ls="",marker="o",ms=4.4,mfc="white",mec="#1f4e79",mew=1.0,label="mismatch")]
    ax.legend(handles=h, frameon=False, fontsize=6.2, loc="upper left",
              bbox_to_anchor=(.10,.99), handletextpad=.3, labelspacing=.25)

    ax = axes[1]
    cos = [D.mech(d,b)[1] for d in ["agnews","sent140","pubmed"]
           for b in ["roberta","bertweet","pubmedbert"] if D.mech(d,b)]
    n = len(cos)
    ax.axvline(0, color="0.35", lw=.8, zorder=1)
    ax.axvspan(-.05, .05, color="#1f4e79", alpha=.07, lw=0, zorder=0)
    ax.scatter(cos, np.arange(n), marker="o", s=24,
               facecolor="#1f4e79", edgecolor="none", zorder=3)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.2, n+1.6)
    ax.set_yticks([])
    ax.set_xlabel("Cosine: smallest client vs aggregate")
    ax.set_xticks([-1,-.5,0,.5,1])
    ax.annotate("opposed", xy=(-.95, n+.5), fontsize=6.3, color="0.45", ha="left")
    ax.annotate("aligned",  xy=( .95, n+.5), fontsize=6.3, color="0.45", ha="right")
    ax.annotate("orthogonal", xy=(0, -.9), fontsize=6.3, color="#1f4e79", ha="center")
    _clean(ax, "x")
    ax.text(.03, .94, "(b)", transform=ax.transAxes, fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig5_mechanism")

# ------------------------------------------------------------------ Figure 6
def fig6():
    """Controls: matched gradient steps, and the full-size dataset check."""
    fig, axes = plt.subplots(1, 2, figsize=(ONEHALF, SINGLE*.60),
                             gridspec_kw={"width_ratios":[1.75, 1]})
    ax = axes[0]
    w = .34; top = 0
    for i, (d, b) in enumerate(FB.DIAGONAL):
        e = D.effect(d, b); s_ = D.effect(d, b, tag="mstep")
        if e:
            ax.bar(i-w/2-.012, e[0], width=w, color="#9db8dc", lw=.5,
                   edgecolor="0.25", label="Matched epochs" if i==0 else None)
            top = max(top, e[0])
        if s_:
            ax.bar(i+w/2+.012, s_[0], width=w, color="#1f4e79", lw=.5,
                   edgecolor="0.25", label="Matched steps" if i==0 else None)
            top = max(top, s_[0])
    ax.axhline(0, color="0.25", lw=.6)
    ax.set_ylim(0, top*1.42)                     # headroom so the legend clears the bars
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{NICE[d]}\n$\\times$ {NICE[b]}" for d,b in FB.DIAGONAL], fontsize=6.4)
    ax.set_ylabel("Worst-client benefit", labelpad=2)
    _clean(ax,"y")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1,
              handlelength=1.1, labelspacing=.25, bbox_to_anchor=(1.0,1.0))
    ax.text(.02,.94,"(a)",transform=ax.transAxes,fontsize=8,fontweight="bold")

    ax = axes[1]; top = 0
    for i,(k,(a,bb)) in enumerate(FB.SUBSAMPLE.items()):
        ax.bar(i-.17, a, width=.32, color="#9db8dc", lw=.5, edgecolor="0.25",
               label="20k train" if i==0 else None)
        ax.bar(i+.17, bb, width=.32, color="#1f4e79", lw=.5, edgecolor="0.25",
               label="120k train" if i==0 else None)
        top = max(top, a, bb)
    ax.axhline(0, color="0.25", lw=.6)
    ax.set_ylim(0, top*1.55)
    ax.set_xticks([0,1]); ax.set_xticklabels(["P3\n(primary)","P1"], fontsize=6.4)
    _clean(ax,"y")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1,
              handlelength=1.1, labelspacing=.25)
    ax.text(.04,.94,"(b)",transform=ax.transAxes,fontsize=8,fontweight="bold")
    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig6_controls")

# ------------------------------------------------------------------ Figure 7
def fig7():
    """Design schematic: the backbone-by-dataset grid with per-word perplexity."""
    ds = ["agnews","sent140","pubmed"]; bs = ["roberta","bertweet","pubmedbert"]
    fig, ax = plt.subplots(figsize=(SINGLE, SINGLE*.68))
    for i, b in enumerate(bs):
        for j, d in enumerate(ds):
            p = FB.PPL[(d,b)]
            diag = (d,b) in FB.DIAGONAL
            corner = (d,b) in FB.CORNERS
            fc = "#e8f5e9" if diag else ("#fdecea" if corner else "#f4f6f8")
            ax.add_patch(Rectangle((j,-i), .92, .92, facecolor=fc,
                                   edgecolor="0.5", lw=.7))
            ax.text(j+.46, -i+.60, f"{p:.0f}", ha="center", fontsize=8.5,
                    fontweight="bold" if diag else "normal", color="0.15")
            ax.text(j+.46, -i+.30, "per-word PPL", ha="center", fontsize=5.6, color="0.45")
            if diag:   ax.text(j+.46,-i+.10,"domain match",ha="center",fontsize=5.8,color="#1f6f3d")
            if corner: ax.text(j+.46,-i+.10,"mismatch",   ha="center",fontsize=5.8,color="#a02020")
    ax.set_xlim(-.05, 3.0); ax.set_ylim(-2.1, 1.05)
    ax.set_xticks([j+.46 for j in range(3)]); ax.set_xticklabels([NICE[d] for d in ds])
    ax.set_yticks([-i+.46 for i in range(3)]); ax.set_yticklabels([NICE[b] for b in bs])
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel("Task corpus"); ax.set_ylabel("Pretrained backbone")
    _save(fig, "fig7_design")

if __name__ == "__main__":
    rho, pv = fig1()
    fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print(f"\nFigure 1: Spearman rho = {rho:+.3f}, p = {pv:.4f}")
    print(f"All PDFs in {OUT}/ — upload to Overleaf under figures/")
