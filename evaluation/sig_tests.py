"""Is the best zero-shot model really better than the others? (paired tests on the same items)
    python sig_tests.py            # writes out/H_significance.csv
For each corpus: the best LLM (by F1) against every other LLM and against always-propaganda.
  dF1 [95% CI] : paired bootstrap of the F1 difference (1,000 resamples of the items)
  McNemar p    : exact two-sided test on the items the two systems label differently
A difference is called significant when the bootstrap interval excludes 0.
"""
import os, re, argparse, numpy as np, pandas as pd
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--new", "--results", dest="new", default=os.path.join(HERE, "..", "run", "results"))
ap.add_argument("--data", default=os.path.join(HERE, "..", "run", "data"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "tables"))
a = ap.parse_args(); rng = np.random.default_rng(1)
MODELS = ["gemma-2-2b-it", "gemma-2-9b-it", "Phi-3-mini-4k-instruct", "Phi-3.5-mini-instruct", "Phi-4-mini-instruct",
          "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct"]
FLAG = re.compile(r'"?is_propaganda"?\s*:\s*"?(0|1|true|false)', re.I)
def preds(m, s):
    d = pd.read_csv(os.path.join(a.new, m, f"{s}.csv")).sort_values("id")
    ok = d["parsed"].astype(str).str.lower().eq("true")
    rec = d["raw_response"].astype(str).map(lambda r: (lambda x: None if x is None else int(x.group(1).lower() in ("1", "true")))(FLAG.search(r)))
    g = pd.read_csv(os.path.join(a.data, {"ptc": "ptc_dev_sentences.csv"}.get(s, f"{s}.csv")))["propaganda"].astype(int).values
    return np.where(ok, d["prediction"].fillna(0), rec.fillna(0)).astype(int), g
def f1(y, p):
    tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
rows = []
for corp, s in [("PTC", "ptc"), ("ArPro", "arpro"), ("Memes", "memes"), ("Code-mixed", "codemix")]:
    P = {}; y = None
    for m in MODELS: P[m], y = preds(m, s)
    P["Always propaganda"] = np.ones_like(y)
    best = max(MODELS, key=lambda m: f1(y, P[m])); idx = rng.integers(0, len(y), (1000, len(y)))
    for m in [x for x in P if x != best]:
        d = np.array([f1(y[i], P[best][i]) - f1(y[i], P[m][i]) for i in idx])
        b = int(((P[best] == y) & (P[m] != y)).sum()); c = int(((P[best] != y) & (P[m] == y)).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(corpus=corp, best=best, F1_best=f1(y, P[best]), other=m, F1_other=f1(y, P[m]), dF1=f1(y, P[best]) - f1(y, P[m]),
                         dF1_lo=lo, dF1_hi=hi, mcnemar_p=p, best_right_other_wrong=b, best_wrong_other_right=c,
                         significant=bool(lo > 0 or hi < 0)))
H = pd.DataFrame(rows); H.to_csv(os.path.join(a.out, "H_significance.csv"), index=False)
for c, g in H.groupby("corpus", sort=False):
    tied = g[~g.significant].other.tolist()
    print(f"{c}: best = {g.best.iloc[0]} (F1 {g.F1_best.iloc[0]:.3f}); not significantly different from: {', '.join(tied) or 'none'}")
