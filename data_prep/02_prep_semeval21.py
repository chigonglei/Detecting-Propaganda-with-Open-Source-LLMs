#!/usr/bin/env python3
"""
Build the unit-level gold standard for SemEval-2021 Task 6, subtask 1 (corpus C2).

Subtask 1 is text-only by design: given the textual content of a meme, identify
the techniques used (multilabel). Images are only needed for subtask 3.

Source: https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus
        (v1.6.3 — gold labels for test released 2021/02/15)
Licence: "free for general research use" (README).

    python3 02_prep_semeval21.py --src SEMEVAL-2021-task6-corpus/data --out ./data

Writes data/C2_{train,dev}.jsonl, same schema as C1:
    {"uid","text","fine":[...],"coarse":[...]}

The paper evaluates on DEV (63 memes); the supervised baselines train on TRAIN.
An empty "coarse" list is a negative unit and a valid gold answer.
"""
import argparse, collections, json, os

# SemEval-2021 T6 (20 techniques) -> SemEval-2023 six coarse categories.
# Unlike PTC, no label straddles two categories: every technique maps to one.
# Three are renamed in SemEval-2023:
#   Glittering generalities (Virtue) -> Appeal to Values
#   Smears                           -> Questioning the Reputation
#   Thought-terminating cliche       -> Conversation Killer
COARSE = {
    "Appeal to authority":                                "Justification",
    "Appeal to fear/prejudice":                           "Justification",
    "Flag-waving":                                        "Justification",
    "Glittering generalities (Virtue)":                   "Justification",
    "Bandwagon":                                          "Justification",
    "Black-and-white Fallacy/Dictatorship":               "Simplification",
    "Causal Oversimplification":                          "Simplification",
    "Doubt":                                              "Attack_on_Reputation",
    "Name calling/Labeling":                              "Attack_on_Reputation",
    "Reductio ad hitlerum":                               "Attack_on_Reputation",
    "Smears":                                             "Attack_on_Reputation",
    "Misrepresentation of Someone's Position (Straw Man)": "Distraction",
    "Presenting Irrelevant Data (Red Herring)":           "Distraction",
    "Whataboutism":                                       "Distraction",
    "Slogans":                                            "Call",
    "Thought-terminating cliché":                         "Call",
    "Exaggeration/Minimisation":                          "Manipulative_Wording",
    "Loaded Language":                                    "Manipulative_Wording",
    "Obfuscation, Intentional vagueness, Confusion":      "Manipulative_Wording",
    "Repetition":                                         "Manipulative_Wording",
}

CATEGORIES = ["Attack_on_Reputation", "Justification", "Simplification",
              "Distraction", "Call", "Manipulative_Wording"]

SPLITS = {"train": "training_set_task1.txt",
          "dev":   "dev_set_task1.txt"}


def build(split, fname, src, out):
    path = os.path.join(src, fname)
    data = json.load(open(path, encoding="utf-8"))
    unknown = {l for r in data for l in r["labels"] if l not in COARSE}
    if unknown:
        raise SystemExit(f"{split}: unmapped labels {unknown} — extend COARSE")

    recs = []
    for r in data:
        fine = sorted(r["labels"])
        coarse = sorted({COARSE[l] for l in fine})
        # Meme text keeps its line breaks; collapse to single spaces for the model.
        text = " ".join(r["text"].split())
        recs.append({"uid": f"C2-{split}-{r['id']}", "text": text,
                     "fine": fine, "coarse": coarse})

    os.makedirs(out, exist_ok=True)
    op = os.path.join(out, f"C2_{split}.jsonl")
    with open(op, "w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pos = sum(1 for r in recs if r["coarse"])
    print(f"\n{split}: {len(recs)} memes -> {op}")
    print(f"  positive {pos}   negative {len(recs)-pos}   "
          f"prevalence {100*pos/len(recs):.1f}%")
    cc = collections.Counter(c for r in recs for c in r["coarse"])
    for cat in CATEGORIES:
        n = cc.get(cat, 0)
        flag = "  << thin" if 0 < n < 30 else ("  << ABSENT" if n == 0 else "")
        print(f"    {n:4d}  {cat}{flag}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True,
                    help="path to SEMEVAL-2021-task6-corpus/data")
    ap.add_argument("--out", default="./data")
    a = ap.parse_args()
    for split, fname in SPLITS.items():
        build(split, fname, a.src, a.out)
    print("\nThe paper evaluates on dev (63 memes).")
