"""Fine-tuned XLM-R baseline for binary propaganda detection.

Usage:
    python xlmr_baseline.py --data ../data --out out/xlmr_out
Trains xlm-roberta-base separately on each corpus's official train split and evaluates
on the same dev items used for the LLM runs (PTC: lines with >= 5 words).
Fixed hyperparameters, no tuning or early stopping on the evaluation items.
Three seeds per corpus; writes per-item predictions and a summary JSON.
"""
import argparse, json, os, time, random
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="xlmr_out")
ap.add_argument("--model", default="xlm-roberta-base")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--maxlen", type=int, default=256)
ap.add_argument("--seeds", default="13,42,2026")
ap.add_argument("--corpora", default="C1,C2,C3,C4")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
NAME = {"C1": "PTC", "C2": "Memes", "C3": "Code-mixed", "C4": "ArPro"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load(c, s):
    R = [json.loads(l) for l in open(f"{a.data}/{c}_{s}.jsonl", encoding="utf-8")]
    if c == "C1":
        R = [r for r in R if len(r["text"].split()) >= 5]
    return R, [1 if r["fine"] else 0 for r in R]

class DS(Dataset):
    def __init__(s, enc, y): s.enc, s.y = enc, y
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        d = {k: torch.tensor(v[i]) for k, v in s.enc.items()}
        d["labels"] = torch.tensor(s.y[i]); return d

def seed_all(sd):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)

tok = AutoTokenizer.from_pretrained(a.model)
summary = []
for c in a.corpora.split(","):
    Rtr, ytr = load(c, "train"); Rte, yte = load(c, "dev")
    etr = tok([r["text"] for r in Rtr], truncation=True, max_length=a.maxlen, padding="max_length")
    ete = tok([r["text"] for r in Rte], truncation=True, max_length=a.maxlen, padding="max_length")
    # class weights from the training split only (inverse frequency)
    n1 = sum(ytr); n0 = len(ytr) - n1
    w = torch.tensor([len(ytr) / (2 * n0), len(ytr) / (2 * n1)], dtype=torch.float, device=dev)
    for sd in [int(x) for x in a.seeds.split(",")]:
        seed_all(sd); t0 = time.time()
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2).to(dev)
        dl = DataLoader(DS(etr, ytr), batch_size=a.bs, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
        steps = len(dl) * a.epochs
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        lossf = torch.nn.CrossEntropyLoss(weight=w)
        model.train()
        for ep in range(a.epochs):
            for b in dl:
                b = {k: v.to(dev) for k, v in b.items()}
                y = b.pop("labels")
                loss = lossf(model(**b).logits, y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad()
        model.eval(); preds = []
        with torch.no_grad():
            for b in DataLoader(DS(ete, yte), batch_size=64):
                b = {k: v.to(dev) for k, v in b.items()}; b.pop("labels")
                preds += model(**b).logits.argmax(-1).cpu().tolist()
        y = np.array(yte); p = np.array(preds)
        P, R, F, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
        r = dict(corpus=NAME[c], seed=sd, n_train=len(ytr), n_eval=len(yte),
                 acc=accuracy_score(y, p), P=P, R=R, F1=F, macroF1=f1_score(y, p, average="macro", zero_division=0),
                 TP=int(((p == 1) & (y == 1)).sum()), FP=int(((p == 1) & (y == 0)).sum()),
                 FN=int(((p == 0) & (y == 1)).sum()), TN=int(((p == 0) & (y == 0)).sum()),
                 minutes=round((time.time() - t0) / 60, 1))
        print(json.dumps(r), flush=True); summary.append(r)
        with open(f"{a.out}/{NAME[c]}_seed{sd}_preds.jsonl", "w") as f:
            for rr, pp in zip(Rte, preds): f.write(json.dumps({"uid": rr["uid"], "gold": int(bool(rr["fine"])), "pred": pp}) + "\n")
        json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1, default=float)
        del model; torch.cuda.empty_cache()
print("done")
