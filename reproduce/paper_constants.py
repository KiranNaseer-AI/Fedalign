"""Constants used only for layout and for the per-word perplexities of the nine cells (also stored in ../alignment_table7.json).
Effect sizes are NOT read from here; make_figures.py recomputes them from results.jsonl and stops if the log is missing."""
"""Verified numbers transcribed from the analysis reports (359 runs, 2026-08-08).

Used only when results.jsonl is unavailable, so figures can be previewed and the
layout checked without Drive access. When the real log is present it always wins.
"""
PPL = {("agnews","roberta"):25.4, ("agnews","bertweet"):65.0,
       ("agnews","distilbert"):76.6, ("agnews","pubmedbert"):221.8,
       ("sent140","roberta"):161.5, ("sent140","bertweet"):222.3,
       ("sent140","pubmedbert"):2458.9,
       ("pubmed","roberta"):44.9, ("pubmed","bertweet"):171.9,
       ("pubmed","pubmedbert"):10.4}

# effect, ci_lo, ci_hi, p, cliffs delta   (P3, alpha=0.1, paired vs TextCNN)
MAIN = {
 ("agnews","roberta"):    (0.124, 0.078, 0.178, 0.013, 0.60),
 ("agnews","bertweet"):   (0.111, 0.068, 0.166, 0.018, 0.52),
 ("agnews","distilbert"): (0.091, 0.030, 0.150, 0.112, None),
 ("agnews","pubmedbert"): (0.017,-0.049, 0.069, 0.657, 0.20),
 ("sent140","roberta"):   (0.074,-0.048, 0.135, 0.291, 0.60),
 ("sent140","bertweet"):  (0.049,-0.154, 0.157, 0.651, 0.60),
 ("sent140","pubmedbert"):(0.015,-0.033, 0.054, 0.568, 0.28),
 ("pubmed","pubmedbert"): (0.208, 0.147, 0.269, 0.004, 1.00),
 ("pubmed","roberta"):    (0.140, 0.099, 0.182, 0.004, 0.76),
 ("pubmed","bertweet"):  (-0.019,-0.054, 0.012, 0.357,-0.20),
}
ALPHA = {  # cell -> {alpha: (effect, lo, hi)}
 ("agnews","roberta"):    {0.1:(0.124,0.078,0.178), 0.3:(0.085,0.040,0.130), 1.0:(0.044,0.005,0.085)},
 ("sent140","bertweet"):  {0.1:(0.049,-0.154,0.157),0.3:(0.142,0.060,0.220), 1.0:(0.122,0.055,0.190)},
 ("pubmed","pubmedbert"): {0.1:(0.208,0.147,0.269),0.3:(0.139,0.085,0.195), 1.0:(0.101,0.060,0.145)},
}
DITTO = {  # cell -> (local, l0.1, l1, l10, fedavg, recovered%)
 ("agnews","roberta"):   (-0.584,-0.539,-0.520,-0.498, 0.124, 12),
 ("sent140","bertweet"): (-0.476,-0.496,-0.490,-0.448, 0.049,  5),
 ("pubmed","pubmedbert"):(-0.221,-0.208,-0.203,-0.202, 0.208,  4),
}
ALGO = {  # cell -> {algo: effect}
 ("agnews","roberta"):   {"fedavg":0.124,"fedprox":0.113,"ffa_lora":0.117,"ditto":-0.520,"local_only":-0.584},
 ("sent140","bertweet"): {"fedavg":0.049,"fedprox":0.041,"ffa_lora":0.038,"ditto":-0.490,"local_only":-0.476},
 ("pubmed","pubmedbert"):{"fedavg":0.208,"fedprox":0.206,"ffa_lora":0.144,"ditto":-0.203,"local_only":-0.221},
}
MECH = {  # cell -> (conflict rate, minority cosine)
 ("agnews","roberta"):    (0.140, 0.014), ("agnews","bertweet"):   (0.109, 0.027),
 ("agnews","pubmedbert"): (0.105, 0.028), ("agnews","distilbert"): (0.144, 0.008),
 ("sent140","bertweet"):  (0.151,-0.002), ("sent140","pubmedbert"):(0.140,-0.005),
 ("sent140","roberta"):   (0.240,-0.025),
 ("pubmed","pubmedbert"): (0.116, 0.038), ("pubmed","bertweet"):   (0.105, 0.016),
 ("pubmed","roberta"):    (0.125, 0.022),
}
LOCAL = {  # cell -> (effect, lo, hi)
 ("agnews","roberta"):    (-0.584,-0.704,-0.471),
 ("sent140","bertweet"):  (-0.476,-0.580,-0.376),
 ("pubmed","pubmedbert"): (-0.221,-0.259,-0.177),
 ("pubmed","bertweet"):   (-0.249,-0.332,-0.165),
 ("sent140","pubmedbert"):(-0.414,-0.530,-0.346),
}
MSTEP = {  # cell -> (epochs, steps)
 ("agnews","roberta"):   (0.124, 0.338),
 ("sent140","bertweet"): (0.049, 0.121),
 ("pubmed","pubmedbert"):(0.208, 0.210),
}
SUBSAMPLE = {"P3": (0.124, 0.083), "P1": (0.106, 0.066)}
DIAGONAL = [("agnews","roberta"),("sent140","bertweet"),("pubmed","pubmedbert")]
CORNERS  = [("pubmed","bertweet"),("sent140","pubmedbert")]
