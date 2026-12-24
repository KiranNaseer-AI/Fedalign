"""
Standard pseudo-log-likelihood (Salazar et al. 2020) rescoring — R1 point 3.

Reuses the exact dataset/backbone HF ids and per-word fertility conversion
from fedalign/align.py and fedalign/core.py, so results are directly
comparable to Table 4 / Table 7 in the manuscript. Independent of any
existing notebook state -- paste into a fresh Colab cell (GPU runtime) and run.

Difference from the manuscript's method:
  Manuscript (align.py::pseudo_perplexity): random 15% of tokens masked per
    pass, 3 passes, batched -- O(1) forward passes per sentence.
  This script: EVERY non-special token masked individually and scored on its
    own forward pass (the literature-standard PLL definition) -- O(L) forward
    passes per sentence, batched across mask positions for GPU efficiency.

N_TEXTS defaults to 1,500, matching the manuscript's original Table 7 sample
size exactly -- so this result needs no "why a different sample size" caveat
in the response letter. Standard PLL is O(sequence length) per text rather
than O(1), so at 1,500 texts x ~10 cells this is a multi-hour run; the script
saves after every completed cell and resumes automatically on rerun.
"""
import json, time, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
N_TEXTS = 1500         # matches the manuscript's original Table 7 sample size
MAX_LEN = 128
MASK_BATCH = 64        # masked-position sub-batches per forward pass
OUT_PATH = "standard_pll_table.json"

BACKBONES = {
    "roberta":    "roberta-base",
    "bertweet":   "vinai/bertweet-base",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "distilbert": "distilbert-base-uncased",   # held-out point, for completeness
}

DATASETS = {
    "agnews":  dict(hf_id="fancyzhx/ag_news",         text_key="text"),
    "sent140": dict(hf_id="stanfordnlp/sentiment140", text_key="text"),
    "pubmed":  dict(hf_id="armanc/pubmed-rct20k",      text_key="text"),
}


def _load_sentiment140_raw(n: int, seed: int):
    """stanfordnlp/sentiment140 has no refs/convert/parquet revision on HF --
    its loading script pulls the raw CSV from Stanford's own archive rather
    than storing data in the repo, so there is nothing for HF's auto-converter
    to see (hence the 404 on the whole revision, not just a wrong path).
    Going straight to the original source instead of routing through HF's
    now-blocked script-dataset machinery."""
    import io, zipfile, requests, pandas as pd
    url = "http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip"
    print(f"    [sentiment140] fetching raw archive from {url} ...")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    csv_name = [fname for fname in zf.namelist() if "training" in fname.lower()][0]
    with zf.open(csv_name) as f:
        df = pd.read_csv(f, encoding="latin-1", header=None,
                          names=["target", "id", "date", "flag", "user", "text"])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))[:n]
    return [str(t) for t in df.iloc[idx]["text"].tolist()]


def load_texts(dataset_key: str, n: int, seed: int):
    """Mirrors fedalign/data.py::_load exactly: some HF datasets (sentiment140)
    ship a loading script that datasets>=4.0 refuses to execute. The fix is
    NOT to guess the parquet path -- it varies per dataset -- but to actually
    list the repo's auto-converted parquet files and group them by split,
    same as the original pipeline does."""
    if dataset_key == "sent140":
        return _load_sentiment140_raw(n, seed)
    spec = DATASETS[dataset_key]
    try:
        ds = load_dataset(spec["hf_id"])
    except (RuntimeError, ValueError) as e:
        if "scripts are no longer supported" not in str(e):
            raise
        from collections import defaultdict
        from huggingface_hub import list_repo_files
        files = [f for f in list_repo_files(spec["hf_id"], repo_type="dataset",
                                             revision="refs/convert/parquet")
                 if f.endswith(".parquet")]
        if not files:
            raise RuntimeError(f"No parquet conversion available for {spec['hf_id']}.")
        groups = defaultdict(list)
        for f in files:
            split_name = f.split("/")[-2] if "/" in f else "train"
            groups[split_name].append(f"hf://datasets/{spec['hf_id']}@refs/convert/parquet/{f}")
        print(f"    [{spec['hf_id']}] script dataset -> parquet, "
              f"splits={ {k: len(v) for k, v in groups.items()} }")
        ds = load_dataset("parquet", data_files=dict(groups))
    split = "train" if "train" in ds else list(ds.keys())[0]
    texts = ds[split][spec["text_key"]]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))[:n]
    return [str(texts[int(i)]) for i in idx]


def standard_pll(hf_id: str, texts, max_len=MAX_LEN, mask_batch=MASK_BATCH):
    """Exact PLL: mask each non-special token individually, average NLL, exp()."""
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(hf_id).to(DEVICE).eval()
    if tok.mask_token_id is None:
        raise RuntimeError(f"{hf_id} has no mask token.")

    total_nll, total_tok, n_pieces, n_words = 0.0, 0, 0, 0
    with torch.no_grad():
        for t in texts:
            enc = tok(t, truncation=True, max_length=max_len, return_tensors="pt")
            ids = enc["input_ids"][0]
            special = torch.tensor([i in tok.all_special_ids for i in ids.tolist()])
            positions = (~special).nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            n_words += len(t.split())
            n_pieces += ids.numel()
            for start in range(0, positions.numel(), mask_batch):
                pos_chunk = positions[start:start + mask_batch]
                batch_ids = ids.unsqueeze(0).repeat(len(pos_chunk), 1).clone()
                labels = torch.full_like(batch_ids, -100)
                for row, p in enumerate(pos_chunk):
                    labels[row, p] = ids[p]
                    batch_ids[row, p] = tok.mask_token_id
                am = torch.ones_like(batch_ids)
                out = model(input_ids=batch_ids.to(DEVICE),
                            attention_mask=am.to(DEVICE),
                            labels=labels.to(DEVICE))
                # loss is already mean NLL over the (single) unmasked-per-row target
                total_nll += float(out.loss.item()) * len(pos_chunk)
                total_tok += len(pos_chunk)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fertility = n_pieces / max(1, n_words)
    mean_nll_per_token = total_nll / max(1, total_tok)
    return {
        "pseudo_ppl_standard": float(np.exp(mean_nll_per_token)),
        "fertility": float(fertility),
        "log_ppl_word_standard": float(mean_nll_per_token * fertility),
        "ppl_word_standard": float(np.exp(mean_nll_per_token * fertility)),
        "n_texts": len(texts), "n_masked_tokens": total_tok,
    }


import os

# Resume support: if this crashes partway (network blip, session timeout),
# rerunning the cell picks up where it left off instead of redoing finished
# cells -- worth having at N_TEXTS=1500 given the run is now hours, not minutes.
rows = []
done = set()
if os.path.exists(OUT_PATH):
    with open(OUT_PATH) as f:
        rows = json.load(f)
    done = {(r["dataset"], r["backbone"]) for r in rows}
    print(f"Resuming: {len(done)} cell(s) already done -- {sorted(done)}")

t0 = time.time()
text_cache = {}
for ds_key in DATASETS:
    for bb_key, hf_id in BACKBONES.items():
        if ds_key != "agnews" and bb_key == "distilbert":
            continue  # distilbert held-out point is AG News only in the manuscript
        if (ds_key, bb_key) in done:
            print(f"[{time.time()-t0:6.0f}s] skipping {bb_key} x {ds_key} (already done)")
            continue
        if ds_key not in text_cache:
            text_cache[ds_key] = load_texts(ds_key, N_TEXTS, SEED)
        print(f"[{time.time()-t0:6.0f}s] scoring {bb_key} x {ds_key} ...")
        r = standard_pll(hf_id, text_cache[ds_key])
        r.update(dataset=ds_key, backbone=bb_key)
        rows.append(r)
        print(f"          ppl_word_standard={r['ppl_word_standard']:.2f}  "
              f"(n_masked_tokens={r['n_masked_tokens']})")
        with open(OUT_PATH, "w") as f:      # save after EVERY cell, not just at the end
            json.dump(rows, f, indent=2)

print(f"\nDone in {time.time()-t0:.0f}s. Wrote {OUT_PATH} -- download it and bring it back.")


# ============================================================================
# R1 point 12 -- can perplexity be scored from a single minority client's OWN
# text (privacy-preserving, no centralized text sample) instead of the pooled
# 1,500-text sample? Appended as a separate cell -- run AFTER the block above
# has completed, since it reuses standard_pll() and the loaded model imports.
#
# NOTE ON SCOPE: this reuses fedalign.partition.dirichlet_partition with the
# same seed/alpha/n_clients as the manuscript's protocol, so it lands on an
# equivalently tiny minority client -- but it is NOT a bit-for-bit
# reproduction of the exact client in the published Table 4 run, since the
# original run's cached, frozen 20k-example subsample (.npz) isn't available
# here. Report it as "same procedure, illustrative client" in the response
# letter, not as reproducing the published client verbatim.
# ============================================================================
import sys
def dirichlet_partition(labels, n_clients, alpha, seed, min_size=10, max_tries=200):
    """Inlined verbatim from fedalign/partition.py so this cell has no dependency
    on the repo being cloned in this session -- same function, same behavior."""
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1
    rng = np.random.default_rng(seed)
    for attempt in range(max_tries):
        idx_per_client = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            props = rng.dirichlet(np.repeat(alpha, n_clients))
            cuts = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx_c, cuts)):
                idx_per_client[k].extend(part.tolist())
        sizes = [len(v) for v in idx_per_client]
        if min(sizes) >= min_size:
            break
    out = []
    for v in idx_per_client:
        arr = np.array(sorted(v), dtype=np.int64)
        rng.shuffle(arr)
        out.append(arr)
    return out

ALPHA, N_CLIENTS, SEED_FOR_PARTITION = 0.1, 10, 0

# AG News: reuse the same load path as above (already cached from the main run)
ds = load_dataset("fancyzhx/ag_news")
texts_all = ds["train"]["text"]
labels_all = np.array(ds["train"]["label"])

rng = np.random.default_rng(SEED)  # same 20k subsample convention as the manuscript
sub_idx = rng.permutation(len(texts_all))[:20000]
sub_texts = [texts_all[int(i)] for i in sub_idx]
sub_labels = labels_all[sub_idx]

shards = dirichlet_partition(sub_labels, N_CLIENTS, ALPHA, SEED_FOR_PARTITION)
sizes = [len(s) for s in shards]
minority_client = int(np.argmin(sizes))
minority_idx = shards[minority_client]
minority_texts = [sub_texts[i] for i in minority_idx]

print(f"Minority client: id={minority_client}, n={len(minority_texts)} "
      f"(client sizes range {min(sizes)}-{max(sizes)})")

with open(OUT_PATH) as f:
    pooled_results = {(r["dataset"], r["backbone"]): r["ppl_word_standard"] for r in json.load(f)}

client_scores = {}
for bb_key, hf_id in BACKBONES.items():
    if bb_key == "distilbert":
        continue
    print(f"scoring {bb_key} on minority client's own {len(minority_texts)} texts ...")
    r = standard_pll(hf_id, minority_texts)
    client_scores[bb_key] = r["ppl_word_standard"]
    pooled_val = pooled_results.get(("agnews", bb_key), float("nan"))
    print(f"  client-local ppl_word_standard={r['ppl_word_standard']:.2f}  "
          f"(pooled-1500 value: {pooled_val:.2f})")

with open("client_local_ppl_check.json", "w") as f:
    json.dump({"minority_client_id": minority_client, "n_texts": len(minority_texts),
               "client_scores": client_scores}, f, indent=2)
print("\nWrote client_local_ppl_check.json -- bring this back along with the ranking it implies.")
