#!/usr/bin/env python3
"""
Build the unit-level gold standard for ArPro (corpus C4).
Arabic news paragraphs, 23 techniques (SemEval-2023 taxonomy, native).

Source:  https://github.com/MaramHasanain/ArMPro   (the repository is named ArMPro;
         its text data IS ArPro — the planned meme subset is not yet released)
Paper:   Hasanain, Ahmad & Alam, LREC-COLING 2024, pp. 2724-2744.
Licence: CC BY-NC-SA 4.0 (repository README).

    python3 04_prep_arpro.py --src ArMPro/dataset/text --out ./data            # V2 (default)
    python3 04_prep_arpro.py --src ArMPro/dataset/text --out ./data --version V1

Writes data/C4_{train,dev}.jsonl, same schema as C1-C3:
    {"uid","text","fine":[...],"coarse":[...]}

V1 vs V2 (checked 26 Sep 2026): identical paragraphs and text. V1 tags negatives
with "no_technique"; V2 uses an empty list. V2 also REMOVES some labels (mostly
Loaded Language and Obfuscation), so a few more paragraphs are negative. The
repository README tables and the paper describe V1. V2 is used by default.

The unit is the paragraph. The paper evaluates on DEV; the supervised baselines train on TRAIN.
"""
import argparse, collections, json, os

# ArPro fine technique -> our six coarse categories. Identical to ArPro's own
# fine-grained_to_coarse-grained_mapping.txt, except that ArPro's "Reputation"
# is written "Attack_on_Reputation" to match C1-C3.
COARSE = {
    "Appeal_to_Time": "Call", "Conversation_Killer": "Call", "Slogans": "Call",
    "Red_Herring": "Distraction", "Straw_Man": "Distraction", "Whataboutism": "Distraction",
    "Appeal_to_Authority": "Justification", "Appeal_to_Fear-Prejudice": "Justification",
    "Appeal_to_Popularity": "Justification", "Appeal_to_Values": "Justification",
    "Flag_Waving": "Justification",
    "Exaggeration-Minimisation": "Manipulative_Wording", "Loaded_Language": "Manipulative_Wording",
    "Obfuscation-Vagueness-Confusion": "Manipulative_Wording", "Repetition": "Manipulative_Wording",
    "Appeal_to_Hypocrisy": "Attack_on_Reputation", "Doubt": "Attack_on_Reputation",
    "Guilt_by_Association": "Attack_on_Reputation", "Name_Calling-Labeling": "Attack_on_Reputation",
    "Questioning_the_Reputation": "Attack_on_Reputation",
    "Causal_Oversimplification": "Simplification",
    "Consequential_Oversimplification": "Simplification",
    "False_Dilemma-No_Choice": "Simplification",
}
RENAME = {"Reputation": "Attack_on_Reputation"}     # ArPro coarse name -> ours
NEG = "no_technique"
CATEGORIES = ["Attack_on_Reputation", "Justification", "Simplification",
              "Distraction", "Call", "Manipulative_Wording"]


def path(src, version, kind, split):
    suffix = "_V2" if version == "V2" else ""
    return os.path.join(src, version, kind, f"ArMPro_{kind}_{split}{suffix}.jsonl")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def build(split, src, version, out):
    fine_rows = load(path(src, version, "multilabel", split))
    their_coarse = {r["paragraph_id"]: {RENAME.get(c, c) for c in r["labels"] if c != NEG}
                    for r in load(path(src, version, "coarse", split))}

    recs, mismatch = [], 0
    for r in fine_rows:
        fine = sorted(t for t in r["labels"] if t != NEG)
        unknown = set(fine) - set(COARSE)
        if unknown:
            raise SystemExit(f"{split}: unmapped labels {unknown}")
        coarse = sorted({COARSE[t] for t in fine})
        if set(coarse) != their_coarse.get(r["paragraph_id"], set()):
            mismatch += 1
        recs.append({"uid": f"C4-{split}-{r['paragraph_id']}",
                     "text": " ".join(r["paragraph"].split()),
                     "fine": fine, "coarse": coarse})

    os.makedirs(out, exist_ok=True)
    op = os.path.join(out, f"C4_{split}.jsonl")
    with open(op, "w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pos = sum(1 for r in recs if r["coarse"])
    print(f"\n{split} ({version}): {len(recs)} paragraphs -> {op}")
    print(f"  positive {pos}   negative {len(recs)-pos}   "
          f"prevalence {100*pos/len(recs):.1f}%   "
          f"coarse disagreements with ArPro's own file: {mismatch}")
    cc = collections.Counter(c for r in recs for c in r["coarse"])
    for cat in CATEGORIES:
        n = cc.get(cat, 0)
        flag = "  << thin" if 0 < n < 30 else ("  << ABSENT" if n == 0 else "")
        print(f"    {n:5d}  {cat}{flag}")
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="path to ArMPro/dataset/text")
    ap.add_argument("--version", default="V2", choices=["V1", "V2"])
    ap.add_argument("--out", default="./data")
    a = ap.parse_args()
    for split in ("train", "dev"):
        recs = build(split, a.src, a.version, a.out)
    print("\nThe paper evaluates on dev (672 paragraphs).")
