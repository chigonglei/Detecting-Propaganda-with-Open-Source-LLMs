"""Build the four evaluation sets used in the paper from the prepared JSONL files.

Run the prep scripts first (01_prep_ptc.py, 02_prep_semeval21.py, 03_prep_salman.py, 04_prep_arpro.py);
they write data/C1..C4_{train,dev}.jsonl from the original datasets. Then:

    python make_eval_sets.py --jsonl ../data --ptc_articles <PTC>/datasets/dev-articles --out ../run/data

Writes
    ptc_dev_sentences.csv   2,925 PTC dev lines with >= 5 words (article_id, sentence, propaganda, technique)
    ptc_dev_articles.json   the 75 PTC dev articles (article_id, article)
    arpro.csv, memes.csv, codemix.csv   dev items in file order (id, sample_id, sentence, fine, coarse, propaganda)
"""
import argparse, glob, json, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--jsonl", required=True); ap.add_argument("--ptc_articles", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
load = lambda c: [json.loads(l) for l in open(os.path.join(a.jsonl, f"{c}_dev.jsonl"), encoding="utf-8")]

# PTC: one line = one unit; keep lines with at least five words; propaganda = overlaps a technique fragment
rows = [r for r in load("C1") if len(r["text"].split()) >= 5]
pd.DataFrame(dict(article_id=["article" + r["article_id"] for r in rows], sentence=[r["text"] for r in rows],
                  propaganda=[int(bool(r["fine"])) for r in rows],
                  technique=[" | ".join(r["fine"]) if r["fine"] else None for r in rows])
             ).to_csv(os.path.join(a.out, "ptc_dev_sentences.csv"), index=False)
arts = [dict(article_id=os.path.basename(f)[:-4], article=open(f, encoding="utf-8").read())
        for f in sorted(glob.glob(os.path.join(a.ptc_articles, "*.txt")))]
json.dump(arts, open(os.path.join(a.out, "ptc_dev_articles.json"), "w", encoding="utf-8"), ensure_ascii=False)
assert len(rows) == 2925 and sum(int(bool(r["fine"])) for r in rows) == 759, "PTC dev set differs from the paper"

for c, name, n in (("C4", "arpro", 672), ("C2", "memes", 63), ("C3", "codemix", 89)):
    rows = load(c); assert len(rows) == n, f"{name}: {len(rows)} items, paper uses {n}"
    pd.DataFrame(dict(id=range(len(rows)), sample_id=[r["uid"] for r in rows], sentence=[r["text"] for r in rows],
                      fine=[" | ".join(r["fine"]) or None for r in rows], coarse=[" | ".join(r["coarse"]) or None for r in rows],
                      propaganda=[int(bool(r["coarse"])) for r in rows])).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
print("evaluation sets written to", a.out)
