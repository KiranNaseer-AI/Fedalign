"""
Times the ORIGINAL random-mask perplexity method (fedalign/align.py's
pseudo_perplexity: 3 passes, random 15% masking per pass, batched) -- the
method the manuscript actually describes in Section 3.4 and recommends to
practitioners. This is distinct from, and much cheaper than, the literature-
standard per-token PLL used for the Reviewer 1 point-3 robustness check.

Answers R1's minor point (iii): "replace 'a small amount of compute' with
the actual wall-clock time/GPU cost required to score one backbone."

Self-contained -- no dependency on the fedalign repo being cloned. Paste
into a fresh Colab cell (GPU runtime) and run; takes well under a minute.
"""
import time, numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForMaskedLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED, N_TEXTS, MAX_LEN, N_PASSES, MASK_PROB, BATCH_SIZE = 42, 1500, 128, 3, 0.15, 32


def pseudo_perplexity_original(hf_id, texts, max_len=MAX_LEN, n_passes=N_PASSES,
                                mask_prob=MASK_PROB, seed=SEED, batch_size=BATCH_SIZE):
    """Verbatim logic from fedalign/align.py::pseudo_perplexity."""
    tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(hf_id).to(DEVICE).eval()
    rng = np.random.default_rng(seed)
    texts = list(texts)
    if len(texts) > len(texts):  # no-op guard, mirrors original bound check
        pass
    total_nll, total_tok = 0.0, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for _ in range(n_passes):
            for s in range(0, len(texts), batch_size):
                batch = texts[s:s + batch_size]
                enc = tok(batch, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
                ids, am = enc["input_ids"], enc["attention_mask"]
                special = torch.tensor([[t in tok.all_special_ids for t in row.tolist()] for row in ids])
                cand = (am.bool()) & (~special)
                probs = torch.rand(ids.shape, generator=g)
                mask = cand & (probs < mask_prob)
                if mask.sum() == 0:
                    continue
                labels = ids.clone(); labels[~mask] = -100
                masked = ids.clone(); masked[mask] = tok.mask_token_id
                out = model(input_ids=masked.to(DEVICE), attention_mask=am.to(DEVICE), labels=labels.to(DEVICE))
                n = int(mask.sum())
                total_nll += float(out.loss.item()) * n
                total_tok += n
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return float(np.exp(total_nll / max(1, total_tok)))


# Time it on one representative backbone/dataset pair, as the reviewer asked
# ("the actual wall-clock time ... required to score one backbone").
ds = load_dataset("fancyzhx/ag_news")
rng = np.random.default_rng(SEED)
idx = rng.permutation(len(ds["train"]))[:N_TEXTS]
texts = [str(ds["train"]["text"][int(i)]) for i in idx]

t0 = time.time()
ppl = pseudo_perplexity_original("roberta-base", texts)
elapsed = time.time() - t0

print(f"RoBERTa x AG News, {N_TEXTS} texts, {N_PASSES} passes: ppl={ppl:.2f}")
print(f"Wall-clock time: {elapsed:.1f}s ({elapsed/60:.2f} min) on this GPU")
print(f"\nPaste this number back -- I'll drop it into the response letter.")
