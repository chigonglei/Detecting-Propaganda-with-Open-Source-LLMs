"""Article-level check of the context effect on PTC.
    python article_bootstrap.py --results ../results/predictions
PTC lines of the same article are not independent. Here whole articles (75) are drawn with replacement
instead of single lines, and the difference F1(with article) - F1(sentence only) is computed again.
Writes results/tables/I_context_article_bootstrap.csv (10,000 resamples, seed 0).
  same : article added, same instructions      conservative : article with the conservative prompt
"""
import argparse, os, re
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "run", "results"))
ap.add_argument("--data", default=os.path.join(HERE, "..", "run", "data"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "tables"))
ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
MODELS = ["gemma-2-2b-it", "gemma-2-9b-it", "Phi-3-mini-4k-instruct", "Phi-3.5-mini-instruct", "Phi-4-mini-instruct",
          "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct"]
FLAG = re.compile(r'"?is_propaganda"?\s*:\s*"?(0|1|true|false)', re.I)
g = pd.read_csv(os.path.join(a.data, "ptc_dev_sentences.csv"))
y = g["propaganda"].astype(int).values; art, _ = pd.factorize(g["article_id"]); K = art.max() + 1
def preds(m, s):
    d = pd.read_csv(os.path.join(a.results, m, f"{s}.csv")).sort_values("id")
    ok = d["parsed"].astype(str).str.lower().eq("true").values
    rec = np.array([int(x.group(1).lower() in ("1", "true")) if x else 0 for x in map(FLAG.search, d["raw_response"].astype(str))])
    return np.where(ok, d["prediction"].fillna(0).astype(int).values, rec)
def per_article(p): return np.stack([np.bincount(art, y * p, K), np.bincount(art, p, K)])
gold = np.bincount(art, y, K)
W = np.random.default_rng(a.seed).multinomial(K, [1 / K] * K, a.boot)          # how often each article is drawn
def f1(c, w): return 2 * (w @ c[0]) / (w @ c[1] + w @ gold)
one = np.ones(K); rows = []
for m in MODELS:
    base = per_article(preds(m, "ptc"))
    for tag, s in (("same", "ptc_ctx_matched"), ("conservative", "ptc_ctx_original")):
        c = per_article(preds(m, s)); d = f1(c, W) - f1(base, W); lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(system=m, condition=tag, dF1=f1(c, one) - f1(base, one), dF1_lo=lo, dF1_hi=hi, significant=bool(lo > 0 or hi < 0)))
r = pd.DataFrame(rows); r.to_csv(os.path.join(a.out, "I_context_article_bootstrap.csv"), index=False)
print(r.round(3).to_string(index=False))
