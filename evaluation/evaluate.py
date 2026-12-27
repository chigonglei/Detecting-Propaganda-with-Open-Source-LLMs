"""Build all result tables of the paper from the per-item results.

    python evaluate.py --results ../run/results --data ../run/data --baselines ../baselines/out --out ../results/tables

Scoring rule (same for every model and setting): the yes/no answer is read from the JSON; if the JSON
is broken or cut off but the field "is_propaganda": 0/1 is readable, that value is used; otherwise the
answer counts as "not propaganda". No item is dropped.
Tables: A detection (all datasets, 95% bootstrap CIs, macro-F1, confusion counts, baselines) | B article
context on PTC | C techniques on PTC (+ per label) | D one coarse category | E compute | F prompt sensitivity
"""
import argparse, collections, glob, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
HERE = os.path.dirname(os.path.abspath(__file__))
import scoring as pb

ap = argparse.ArgumentParser()
ap.add_argument("--new", "--results", dest="new", default=os.path.join(HERE, "..", "run", "results"))
ap.add_argument("--data", default=os.path.join(HERE, "..", "run", "data"))
ap.add_argument("--baselines", default=os.path.join(HERE, "..", "baselines", "out"))
ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "tables"))
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

MODELS = ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct",
          "gemma-2-2b-it", "gemma-2-9b-it", "Phi-3-mini-4k-instruct", "Phi-3.5-mini-instruct", "Phi-4-mini-instruct"]
KEY = dict(zip(MODELS, ["qwen25_15b", "qwen25_3b", "qwen25_7b", "llama32_3b", "llama31_8b",
                        "gemma2_2b", "gemma2_9b", "phi3_mini", "phi35_mini", "phi4_mini"]))
PARAMS = dict(zip(MODELS, [1.5, 3.1, 7.6, 3.2, 8.0, 2.6, 9.2, 3.8, 3.8, 3.8]))
CORPORA = {"PTC": "ptc", "ArPro": "arpro", "Memes": "memes", "Code-mixed": "codemix"}
FLAG = re.compile(r'"?is_propaganda"?\s*:\s*"?(0|1|true|false)', re.I)
def recover(raw):
    m = FLAG.search(str(raw)); return None if m is None else int(m.group(1).lower() in ("1", "true"))

def load_new(model, setting, n_expected):
    f = os.path.join(a.new, model, f"{setting}.csv")
    if not os.path.exists(f): return None
    d = pd.read_csv(f)
    if len(d) != n_expected or d.id.nunique() != n_expected: return None      # still running
    d = d.sort_values("id").reset_index(drop=True)
    parsed = d["parsed"].astype(str).str.lower().eq("true")
    rec = d["raw_response"].map(recover)
    pred = np.where(parsed, d["prediction"].fillna(0), rec.fillna(0)).astype(int)
    status = np.where(parsed, "ok", np.where(rec.notna(), "recovered", "unparsed"))
    return pd.DataFrame(dict(pred=pred, status=status, raw=d["raw_response"].astype(str),
                             cat=d["category"].fillna("").astype(str), src="new"))

def counts(y, p):
    y, p = np.asarray(y, int), np.asarray(p, int)
    return dict(TP=int(((p == 1) & (y == 1)).sum()), FP=int(((p == 1) & (y == 0)).sum()),
                FN=int(((p == 0) & (y == 1)).sum()), TN=int(((p == 0) & (y == 0)).sum()))
def metrics(y, p):
    c = counts(y, p); n = sum(c.values())
    P = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
    R = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(n=n, acc=(c["TP"] + c["TN"]) / n, P=P, R=R, F1=F, macroF1=f1_score(y, p, average="macro", zero_division=0),
                flag_rate=(c["TP"] + c["FP"]) / n, **c)
def boot_idx(n): return rng.integers(0, n, (a.boot, n))
def ci(y, p, idx): return np.percentile([metrics(y[i], p[i])["F1"] for i in idx], [2.5, 97.5])

# ---------- gold ----------
ptc_old = pd.read_csv(os.path.join(a.data, "ptc_dev_sentences.csv"))
GOLD = {"ptc": ptc_old["propaganda"].astype(int).values}
GDATA = {}
for s in ("arpro", "memes", "codemix"):
    g = pd.read_csv(os.path.join(a.data, f"{s}.csv")).sort_values("id").reset_index(drop=True)
    GDATA[s] = g; GOLD[s] = g["propaganda"].astype(int).values
assert len(GOLD["ptc"]) == 2925 and GOLD["ptc"].sum() == 759

# ---------- predictions ----------
P, missing = {}, []
for m in MODELS:
    for corp, s in CORPORA.items():
        d = load_new(m, s, len(GOLD[s]))
        if d is None: missing.append(f"{m} / {corp}"); continue
        P[(m, s)] = d

# ---------- Table A: detection ----------
rows = []
for corp, s in CORPORA.items():
    y = GOLD[s]; idx = boot_idx(len(y))
    for m in MODELS:
        d = P[(m, s)]; met = metrics(y, d.pred.values); lo, hi = ci(y, d.pred.values, idx)
        rows.append(dict(corpus=corp, system=m, kind="LLM zero-shot", source=d.src.iloc[0], F1_lo=lo, F1_hi=hi,
                         unparsed=int((d.status == "unparsed").sum()), recovered=int((d.status == "recovered").sum()), **met))
    rows.append(dict(corpus=corp, system="Always propaganda", kind="trivial", source="", **metrics(y, np.ones_like(y))))
tf = os.path.join(a.baselines, "tfidf_results.json")
for r in json.load(open(tf)):
    rows.append(dict(corpus=r["corpus"], system="TF-IDF + LR", kind="supervised", source="new", n=r["n_eval"], acc=r["acc"], P=r["P"], R=r["R"],
                     F1=r["F1"], macroF1=r["macroF1"], F1_lo=r["F1_lo"], F1_hi=r["F1_hi"], TP=r["TP"], FP=r["FP"], FN=r["FN"], TN=r["TN"]))
X = pd.DataFrame(json.load(open(os.path.join(a.baselines, "xlmr_out", "summary.json"))))
for corp, g in X.groupby("corpus"):
    rows.append(dict(corpus=corp, system="XLM-R base (mean of 3 seeds)", kind="supervised", source="new", n=int(g.n_eval.iloc[0]),
                     acc=g.acc.mean(), P=g.P.mean(), R=g.R.mean(), F1=g.F1.mean(), F1_sd=g.F1.std(), macroF1=g.macroF1.mean(),
                     F1_lo=g.F1.min(), F1_hi=g.F1.max()))
det = pd.DataFrame(rows)
# class-specific scores for the "not propaganda" class, from the same confusion counts
det["P_not"] = det.TN / (det.TN + det.FN); det["R_not"] = det.TN / (det.TN + det.FP); det["F1_not"] = 2 * det.TN / (2 * det.TN + det.FP + det.FN)
det.to_csv(os.path.join(a.out, "A_detection_all.csv"), index=False)

# ---------- Table B: article context on PTC ----------
y = GOLD["ptc"]; idx = boot_idx(len(y)); crow = []
def ctx_new(m, setting): return load_new(m, setting, len(y))
def ctx_old(m): return None
for m in MODELS:
    p0 = P[(m, "ptc")].pred.values; m0 = metrics(y, p0)
    r = dict(system=m, F1_sentence=m0["F1"], P_sentence=m0["P"], R_sentence=m0["R"], flag_sentence=m0["flag_rate"])
    for tag, d in (("same", ctx_new(m, "ptc_ctx_matched")),
                   ("old", ctx_new(m, "ptc_ctx_original") if ctx_new(m, "ptc_ctx_original") is not None else ctx_old(m))):
        if d is None: r[f"F1_{tag}"] = np.nan; continue
        p1 = d.pred.values; m1 = metrics(y, p1)
        dd = [metrics(y[i], p1[i])["F1"] - metrics(y[i], p0[i])["F1"] for i in idx]
        r.update({f"F1_{tag}": m1["F1"], f"P_{tag}": m1["P"], f"R_{tag}": m1["R"], f"flag_{tag}": m1["flag_rate"],
                  f"dF1_{tag}": m1["F1"] - m0["F1"], f"dF1_{tag}_lo": np.percentile(dd, 2.5), f"dF1_{tag}_hi": np.percentile(dd, 97.5),
                  f"source_{tag}": d.src.iloc[0]})
        if "status" in d: r[f"unparsed_{tag}"] = int((d.status == "unparsed").sum())
    crow.append(r)
pd.DataFrame(crow).to_csv(os.path.join(a.out, "B_context_ptc.csv"), index=False)

# ---------- Table C: techniques on PTC ----------
def sets(col, sep="|"):
    return [set() if pd.isna(t) or str(t).strip() == "" else {x.strip() for x in str(t).split(sep)} for t in col]
C1lab = sorted({g for _, g in pb.INVENTORY["C1"]})
gold = sets(ptc_old["technique"]); gc = [{c for l in s for c in pb.COARSE_OF["C1"][l]} for s in gold]
trow, perlab, percoarse = [], [], []
for m in MODELS:
    pf, oov, nt = [], 0, 0
    for raw, pr in zip(P[(m, "ptc")].raw, P[(m, "ptc")].pred):
        _, techs, _ = pb.parse_response(raw)
        if pr == 0: techs = []
        g, o = pb.map_techniques("C1", techs); pf.append(set(g)); oov += len(o); nt += len(techs)
    fine = pb._multilabel(gold, pf, C1lab)
    pc = [{c for l in s for c in pb.COARSE_OF["C1"][l]} for s in pf]; coarse = pb._multilabel(gc, pc, pb.COARSE_CATEGORIES)
    trow.append(dict(system=m, source=P[(m, "ptc")].src.iloc[0], fine_microP=fine["micro"]["precision"], fine_microR=fine["micro"]["recall"],
                     fine_microF1=fine["micro"]["f1"], fine_macroF1=fine["macro_over_present"]["f1"], coarse_microF1=coarse["micro"]["f1"],
                     coarse_macroF1=coarse["macro_over_present"]["f1"], names_outside_list_pct=100 * oov / max(1, nt)))
    for l in C1lab: perlab.append(dict(system=m, label=l, **fine["per_label"][l]))
    for c in pb.COARSE_CATEGORIES: percoarse.append(dict(system=m, category=c, **coarse["per_label"][c]))
bf = pb._multilabel(gold, [{"Loaded_Language"}] * len(gold), C1lab); bc = pb._multilabel(gc, [{"Manipulative_Wording"}] * len(gc), pb.COARSE_CATEGORIES)
trow.append(dict(system="Majority label (Loaded_Language / Manipulative_Wording)", fine_microP=bf["micro"]["precision"], fine_microR=bf["micro"]["recall"],
                 fine_microF1=bf["micro"]["f1"], fine_macroF1=bf["macro_over_present"]["f1"], coarse_microF1=bc["micro"]["f1"],
                 coarse_macroF1=bc["macro_over_present"]["f1"]))
pd.DataFrame(trow).to_csv(os.path.join(a.out, "C_technique_ptc.csv"), index=False)
pd.DataFrame(percoarse).to_csv(os.path.join(a.out, "C_technique_ptc_per_category.csv"), index=False)
pd.DataFrame(perlab).to_csv(os.path.join(a.out, "C_technique_ptc_per_label.csv"), index=False)

# ---------- Table D: coarse category on ArPro, Memes, Code-mixed ----------
CANON = {"ATTACK ON REPUTATION": "Attack_on_Reputation", "JUSTIFICATION": "Justification", "DISTRACTION": "Distraction",
         "SIMPLIFICATION": "Simplification", "CALL": "Call", "MANIPULATIVE WORDING": "Manipulative_Wording"}
crows, shares, percat = [], [], []
for corp, s in (("ArPro", "arpro"), ("Memes", "memes"), ("Code-mixed", "codemix")):
    g = sets(GDATA[s]["coarse"]); gcount = collections.Counter(x for t in g for x in t)
    maj = gcount.most_common(1)[0][0]; pos = [t for t in g if t]; pooled = collections.Counter()
    for m in MODELS:
        d = P[(m, s)]; cat = d.cat.str.strip().str.upper().str.replace("_", " ")
        cat = np.where(d.pred.values == 1, cat, "")
        pred = [{CANON[c]} if c in CANON else set() for c in cat]
        ml = pb._multilabel(g, pred, pb.COARSE_CATEGORIES)
        for c in pb.COARSE_CATEGORIES: percat.append(dict(corpus=corp, system=m, category=c, **ml["per_label"][c]))
        tp = [(gg, pp) for gg, pp, pr in zip(g, pred, d.pred) if gg and pr == 1]
        crows.append(dict(corpus=corp, system=m, source=d.src.iloc[0], microF1=ml["micro"]["f1"], macroF1=ml["macro_over_present"]["f1"],
                          category_acc_on_hits=np.mean([bool(gg & pp) for gg, pp in tp]) if tp else np.nan,
                          invalid_category=int(sum(1 for c in cat if c and c not in CANON))))
        pooled.update(CANON.get(c, "invalid") for c in cat if c)
    mb = pb._multilabel(g, [{maj}] * len(g), pb.COARSE_CATEGORIES)
    crows.append(dict(corpus=corp, system=f"Majority category ({maj})", microF1=mb["micro"]["f1"], macroF1=mb["macro_over_present"]["f1"],
                      category_acc_on_hits=np.mean([maj in t for t in pos])))
    gt, pt = sum(gcount.values()), sum(pooled.values())
    for c in pb.COARSE_CATEGORIES + ["invalid"]:
        shares.append(dict(corpus=corp, category=c, gold_share=gcount[c] / gt, pred_share=pooled[c] / pt))
pd.DataFrame(crows).to_csv(os.path.join(a.out, "D_coarse_category.csv"), index=False)
pd.DataFrame(percat).to_csv(os.path.join(a.out, "D_coarse_category_per_category.csv"), index=False)
pd.DataFrame(shares).to_csv(os.path.join(a.out, "D_category_shares.csv"), index=False)

# ---------- Table E: compute (inference time, GPU memory) ----------
erow = []
for m in MODELS:
    f = os.path.join(a.new, m, "run_info.json")
    if not os.path.exists(f): continue
    ri = json.load(open(f))
    for st in ri.get("settings_done", []):
        erow.append(dict(system=m, params_B=PARAMS[m], setting=st["setting"], n=st["n"], seconds_per_item=st["seconds_per_item"],
                         total_minutes=st["n"] * st["seconds_per_item"] / 60, peak_gpu_GB=st["peak_gpu_GB"], load_seconds=ri.get("load_seconds"),
                         gpu=ri.get("gpu"), dtype=ri.get("dtype")))
if erow:      # the released predictions hold no timing files; then the existing E_compute.csv is kept
    pd.DataFrame(erow).to_csv(os.path.join(a.out, "E_compute.csv"), index=False)
else:
    print("no run_info.json found: E_compute.csv left unchanged")

# ---------- Table F: prompt sensitivity on PTC ----------
frow = []
y = GOLD["ptc"]; idx = boot_idx(len(y))
for m in MODELS:
    for s in ("ptc", "ptc_v1", "ptc_v2"):
        d = P[(m, "ptc")] if s == "ptc" else load_new(m, s, len(y))
        if d is None or (s == "ptc" and d.src.iloc[0] != "new"): continue
        met = metrics(y, d.pred.values); lo, hi = ci(y, d.pred.values, idx)
        frow.append(dict(system=m, prompt={"ptc": "original", "ptc_v1": "v1 short neutral", "ptc_v2": "v2 analyst"}[s],
                         F1_lo=lo, F1_hi=hi, unparsed=int((d.status == "unparsed").sum()), **met))
F = pd.DataFrame(frow)
F = F[F.system.isin(F.groupby("system").size().loc[lambda x: x > 1].index)] if len(F) else F
F.to_csv(os.path.join(a.out, "F_prompt_sensitivity.csv"), index=False)

# ---------- label mapping (gold technique -> coarse category) ----------
mp = [dict(corpus={"C1": "PTC", "C2": "Memes and Code-mixed", "C4": "ArPro"}[k], gold_label=l, coarse_category=" | ".join(pb.COARSE_OF[k][l]))
      for k in ("C1", "C2", "C4") for l in sorted(pb.COARSE_OF[k])]
pd.DataFrame(mp).to_csv(os.path.join(a.out, "label_mapping.csv"), index=False)

# ---------- class distribution ----------
pd.DataFrame([dict(corpus=c, n=len(GOLD[s]), propaganda=int(GOLD[s].sum()), not_propaganda=int(len(GOLD[s]) - GOLD[s].sum()))
              for c, s in CORPORA.items()]).to_csv(os.path.join(a.out, "class_distribution.csv"), index=False)
print("written to", a.out); print("missing or unfinished:", missing or "none")
