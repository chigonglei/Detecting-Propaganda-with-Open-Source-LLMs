#!/usr/bin/env python3
"""
Build the unit-level gold standard for PTC (corpus C1).

Projects fragment-level technique labels onto lines (PTC stores one sentence
per line; line 0 of each article is the title), maps the 14 PTC techniques
onto the six coarse SemEval-2023 categories, and writes JSONL.

Verified on dev: 1,063 fragments -> 791 positive lines, 0 unmatched.

    python3 01_prep_ptc.py --ptc <PTC>/datasets --out ./data

Outputs data/C1_dev.jsonl and data/C1_train.jsonl with one record per line:
    {"uid","article_id","line_idx","is_title","text","fine":[...],"coarse":[...]}

An empty "coarse" list is a NEGATIVE unit and is a valid gold answer.
Negatives are kept: they are the only source of false positives, and
without them precision is unmeasurable.
"""
import argparse, collections, glob, json, os

# PTC's 14 task techniques -> SemEval-2023 coarse categories.
# Source for the six categories: https://propaganda.math.unipd.it/semeval2023task3/
# NOTE the last entry: PTC merges two techniques that belong to DIFFERENT
# coarse categories, so it maps to both.
COARSE = {
    "Loaded_Language":                    ["Manipulative_Wording"],
    "Repetition":                         ["Manipulative_Wording"],
    "Exaggeration,Minimisation":          ["Manipulative_Wording"],
    "Name_Calling,Labeling":              ["Attack_on_Reputation"],
    "Doubt":                              ["Attack_on_Reputation"],
    "Appeal_to_fear-prejudice":           ["Justification"],
    "Flag-Waving":                        ["Justification"],
    "Appeal_to_Authority":                ["Justification"],
    "Causal_Oversimplification":          ["Simplification"],
    "Black-and-White_Fallacy":            ["Simplification"],
    "Whataboutism,Straw_Men,Red_Herring": ["Distraction"],
    "Slogans":                            ["Call"],
    "Thought-terminating_Cliches":        ["Call"],
    "Bandwagon,Reductio_ad_hitlerum":     ["Justification", "Attack_on_Reputation"],
}

CATEGORIES = ["Attack_on_Reputation", "Justification", "Simplification",
              "Distraction", "Call", "Manipulative_Wording"]


def load_articles(folder):
    arts = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        aid = os.path.basename(f)[len("article"):-len(".txt")]
        text = open(f, encoding="utf-8").read()
        lines, pos = [], 0
        for ln in text.split("\n"):
            lines.append((pos, pos + len(ln), ln))
            pos += len(ln) + 1          # +1 for the newline
        arts[aid] = lines
    return arts


def load_labels(path):
    lab = collections.defaultdict(list)
    if not os.path.exists(path):
        return lab
    for row in open(path, encoding="utf-8"):
        p = row.rstrip("\n").split("\t")
        if len(p) >= 4:
            lab[p[0]].append((p[1], int(p[2]), int(p[3])))
    return lab


def build(split, ptc_dir, out_dir):
    arts = load_articles(os.path.join(ptc_dir, f"{split}-articles"))
    lab = load_labels(os.path.join(ptc_dir, f"{split}-task-flc-tc.labels"))

    fine = collections.defaultdict(set)
    unmatched = 0
    for aid, frags in lab.items():
        if aid not in arts:
            unmatched += len(frags)
            continue
        for tech, s, e in frags:
            hit = False
            for i, (ls, le, txt) in enumerate(arts[aid]):
                if s < le and e > ls and txt.strip():   # overlap, non-blank
                    fine[(aid, i)].add(tech)
                    hit = True
            if not hit:
                unmatched += 1

    recs = []
    for aid, lines in arts.items():
        for i, (ls, le, txt) in enumerate(lines):
            if not txt.strip():
                continue
            f = sorted(fine.get((aid, i), []))
            c = sorted({x for t in f for x in COARSE[t]})
            recs.append({"uid": f"C1-{split}-{aid}-{i}", "article_id": aid,
                         "line_idx": i, "is_title": i == 0, "text": txt.strip(),
                         "fine": f, "coarse": c})

    if not recs:
        print(f"\n{split}: no articles found under "
              f"{os.path.join(ptc_dir, split + '-articles')} — check --ptc")
        return

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"C1_{split}.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    pos = sum(1 for r in recs if r["coarse"])
    print(f"\n{split}: {len(arts)} articles -> {len(recs)} units   ({path})")
    print(f"  positive {pos}   negative {len(recs)-pos}   "
          f"prevalence {100*pos/len(recs):.1f}%   unmatched fragments {unmatched}")
    cc = collections.Counter(c for r in recs for c in r["coarse"])
    for cat in CATEGORIES:
        n = cc.get(cat, 0)
        flag = "  << thin" if 0 < n < 30 else ("  << ABSENT" if n == 0 else "")
        print(f"    {n:5d}  {cat}{flag}")
    if unmatched:
        print("  !! unmatched fragments > 0 — check the offset convention")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptc", required=True, help="path to ptc-corpus/datasets")
    ap.add_argument("--out", default="./data")
    a = ap.parse_args()
    for split in ("dev", "train"):
        build(split, a.ptc, a.out)
    print("\nThe paper evaluates on dev lines with at least five words (2,925).")
