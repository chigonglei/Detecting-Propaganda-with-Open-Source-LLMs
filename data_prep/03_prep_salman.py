#!/usr/bin/env python3
"""
Build the unit-level gold standard for Salman et al. (2023) — corpus C3.
Code-switched English / Roman Urdu social media text, 20 techniques at fragment
level, 1,030 texts.

Source:  https://github.com/umar1997/propaganda-codeswitched-text   (MIT licence)
Paper:   Salman, Hanif, Shehata & Nakov, EMNLP 2023, pp. 16794-16812.
Splits:  the OFFICIAL splits in Models/Data_Files/Splits/, made by the authors
         with multilabel iterative stratification (train 786 / val 89).

    python3 03_prep_salman.py \
        --src propaganda-codeswitched-text/Models/Data_Files/Splits --out ./data

Writes data/C3_{train,dev}.jsonl, same schema as C1 and C2:
    {"uid","text","fine":[...],"coarse":[...]}

The unit is the whole text. Fragment labels are collapsed to the set of
techniques present in the text.

The paper evaluates on DEV (the official validation split, 89 texts); the supervised
baselines train on TRAIN.

The 20-technique inventory is IDENTICAL to SemEval-2021 Task 6 (C2), so the
C2 -> C3 comparison needs no harmonisation at the fine level.
"""
import argparse, collections, json, os

# Same mapping as C2 — the two corpora share the inventory exactly.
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

# Official file -> our split name ("val" is called "dev" for consistency).
SPLITS = {"train": "train_split.json",
          "dev":   "val_split.json"}


def build(split, fname, src, out):
    data = json.load(open(os.path.join(src, fname), encoding="utf-8"))
    recs = []
    for key, ex in data.items():
        techs = {lab["technique"] for lab in ex["labels"]}
        unknown = techs - set(COARSE)
        if unknown:
            raise SystemExit(f"{split}/{key}: unmapped labels {unknown}")
        fine = sorted(techs)
        coarse = sorted({COARSE[t] for t in fine})
        recs.append({"uid": f"C3-{split}-{ex.get('id', key)}",
                     "text": " ".join(ex["text"].split()),
                     "fine": fine, "coarse": coarse})

    os.makedirs(out, exist_ok=True)
    op = os.path.join(out, f"C3_{split}.jsonl")
    with open(op, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    pos = sum(1 for r in recs if r["coarse"])
    print(f"\n{split}: {len(recs)} texts -> {op}")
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
                    help="path to propaganda-codeswitched-text/Models/Data_Files/Splits")
    ap.add_argument("--out", default="./data")
    a = ap.parse_args()
    for split, fname in SPLITS.items():
        build(split, fname, a.src, a.out)
    print("\nThe paper evaluates on dev (89 texts).")
