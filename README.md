# Detecting Propaganda with Open-Source LLMs: A Zero-Shot Benchmarking

Code, prompts, per-item model outputs and result tables for the paper

<!-- >  R. Khuraijam, S. Khoirom, M. J. Roy. *Detecting Propaganda with Open-Source LLMs: A Zero-Shot Benchmarking.*
> In: Proceedings of the 13th International Conference on Mathematics and Computing (ICMC 2027),
> Lecture Notes in Networks and Systems, Springer (2027). -->

Ten small instruction-tuned open-source LLMs (1.5B–9B parameters) are evaluated zero-shot for
propaganda detection, technique classification and coarse category classification on four public
datasets in English, Arabic and code-mixed English–Roman Urdu, under one fixed protocol.

## Contents

| Folder | What it holds |
|---|---|
| `prompts/` | The full prompts used in the paper, with all technique definitions (plain text) |
| `data_prep/` | Scripts that turn the original datasets into the evaluation sets |
| `run/` | Inference: one script runs one model on every setting; a queue script runs a list of models |
| `baselines/` | TF-IDF + logistic regression and fine-tuned XLM-R baselines |
| `evaluation/` | Scoring, all result tables, significance tests and figures |
| `results/predictions/` | Per-item outputs of every model and setting; quoted dataset text is removed |
| `results/tables/`, `results/figures/` | The tables and figures of the paper, and the supplementary tables |

### Prompts

| File | Used for |
|---|---|
| `ptc_sentence.txt` | PTC, sentence only: instructions, 17 technique definitions, JSON format |
| `ptc_with_article_user_message.txt` | PTC with the article, same instructions: the user message |
| `ptc_with_article_conservative.txt` | PTC with the article, conservative prompt (answer is only 0 or 1) |
| `ptc_v1_short_neutral.txt`, `ptc_v2_analyst.txt` | The two reworded instructions of the prompt-sensitivity test |
| `coarse_category.txt` | ArPro, memes and code-mixed: six categories with their definitions, JSON format |

## Models

gemma-2-2b-it, gemma-2-9b-it, Phi-3-mini-4k-instruct, Phi-3.5-mini-instruct, Phi-4-mini-instruct,
Qwen2.5-1.5B-Instruct, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, Llama-3.2-3B-Instruct,
Llama-3.1-8B-Instruct (Hugging Face Hub, unmodified weights). Gemma and Llama require accepting their
licences on the Hub.

## Datasets

The datasets are **not redistributed** here. Obtain them from their authors, under their licences:

| Dataset | Source | Split used | Items |
|---|---|---|---|
| PTC (Da San Martino et al., EMNLP 2019) | <https://propaganda.math.unipd.it/> | dev, lines with ≥ 5 words | 2,925 (759 propaganda) |
| ArPro (Hasanain et al., LREC-COLING 2024) | <https://github.com/MaramHasanain/ArMPro> (label release V2) | dev | 672 (418) |
| SemEval-2021 Task 6, text only (Dimitrov et al., 2021) | <https://github.com/di-dimitrov/SEMEVAL-2021-task6-corpus> | dev | 63 (48) |
| Code-mixed English–Roman Urdu (Salman et al., EMNLP 2023) | <https://github.com/umar1997/propaganda-codeswitched-text> (official splits) | dev (validation) | 89 (84) |

```bash
cd data_prep
python 01_prep_ptc.py      --ptc <PTC>/datasets                                          --out ../data
python 02_prep_semeval21.py --src SEMEVAL-2021-task6-corpus/data                          --out ../data
python 03_prep_salman.py   --src propaganda-codeswitched-text/Models/Data_Files/Splits    --out ../data
python 04_prep_arpro.py    --src ArMPro/dataset/text                                     --out ../data
python make_eval_sets.py --jsonl ../data --ptc_articles <PTC>/datasets/dev-articles --out ../run/data
```
`make_eval_sets.py` checks that the item counts match the paper.

## Running the models

```bash
pip install -r requirements.txt
huggingface-cli login                      # for Gemma and Llama
cd run
python run_model.py --model Qwen/Qwen2.5-7B-Instruct                      # all main settings
python run_model.py --model Qwen/Qwen2.5-7B-Instruct --settings ptc_ctx --ctx original   # conservative with-article prompt
python run_model.py --model Qwen/Qwen2.5-7B-Instruct --settings ptc_v1,ptc_v2           # reworded instructions
bash run_queue.sh 0 models.txt             # all ten models on GPU 0, one after another
```
Settings: `ptc` (sentence only), `ptc_ctx` (with the source article), `arpro`, `memes`, `codemix`.
`ptc_ctx` writes `ptc_ctx_matched.csv` (default, `--ctx matched`) or `ptc_ctx_original.csv`
(`--ctx original`), rather than `ptc_ctx.csv`.
Results go to `run/results/<model>/<setting>.csv`, with timing and GPU memory in `run_info.json`.
A run can be stopped and restarted; finished items are skipped. Downloaded model weights are deleted
after each run unless `--keep_weights` is passed.

Protocol: greedy decoding, float16, at most 100 new tokens, one item at a time (`attn_implementation="eager"`
for Gemma, Llama and Phi; library default for Qwen). Qwen and Llama get
the instructions as the system message and the item as the user message; Gemma (no system role) and
Phi get both in one user message. Answers are JSON; if the JSON is cut off but `is_propaganda` is
readable, that value is used; any other unreadable answer counts as "not propaganda". Exception:
`ptc_ctx_original` (conservative with-article prompt) uses a single user message for all models,
expects only `0` or `1`, and defaults to `--ctx_tokens 10` (100 for Llama-3.2-3B).
Paper runs: one NVIDIA RTX A5000 (24 GB), PyTorch 2.14, Transformers 5.17, CUDA 12.6, Python 3.12.

## Baselines

```bash
cd baselines
python tfidf_baseline.py ../data out
python xlmr_baseline.py  --data ../data --out out/xlmr_out    # seeds 13, 42, 2026
```

## Tables, significance tests and figures

```bash
cd evaluation
python evaluate.py      # results/tables/A_... to F_...
python sig_tests.py     # results/tables/H_significance.csv
python article_bootstrap.py   # results/tables/I_context_article_bootstrap.csv
python make_figures.py  # results/figures/
```
`evaluate.py`, `sig_tests.py` and `article_bootstrap.py` default to `../run/results`. To score the
released outputs without rerunning the models, pass `--results ../results/predictions` to each of
them (the dataset files from `make_eval_sets.py` are still needed for the gold labels). Because
`results/predictions/` holds no `run_info.json`, `evaluate.py` leaves `E_compute.csv` unchanged in
that mode.

| File in `results/tables/` | Content | In the paper |
|---|---|---|
| `class_distribution.csv` | Item and propaganda counts per evaluation set | Table 1 |
| `A_detection_all.csv` | Detection, all models and baselines: P, R, F1 with 95% bootstrap interval (min–max across 3 seeds for XLM-R mean; blank for Always propaganda), macro-F1, scores of the "not propaganda" class, and confusion counts (TP, FP, FN, TN); "not propaganda" scores and confusion counts are blank for XLM-R mean | Table 2 |
| `B_context_ptc.csv` | PTC with and without the article (`same` = same instructions, `old` = conservative prompt) | Table 3 |
| `C_technique_ptc.csv` | PTC techniques: micro-F1 and macro-F1, 14 labels and 6 categories | Table 5 |
| `C_technique_ptc_per_label.csv` | PTC: precision, recall, F1 of each of the 14 techniques, for each model | Table 6 (one model) |
| `C_technique_ptc_per_category.csv` | PTC: precision, recall, F1 of each of the 6 categories, for each model | supplementary |
| `D_coarse_category.csv` | ArPro, memes, code-mixed: micro-F1 and macro-F1 of the predicted category | Table 5 |
| `D_coarse_category_per_category.csv` | ArPro, memes, code-mixed: precision, recall, F1 of each category, for each model | supplementary |
| `D_category_shares.csv` | Gold and predicted category shares | Fig. 1 |
| `E_compute.csv` | Seconds per item and peak GPU memory (63 runs; `gemma-2-2b-it` / `ptc_ctx_original` was not timed) | Sect. 5.4 |
| `F_prompt_sensitivity.csv` | Three wordings of the instructions on PTC (`Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct` only) | Table 4 |
| `H_significance.csv` | Paired tests against the best model of each dataset | Sect. 5.1 |
| `I_context_article_bootstrap.csv` | Article effect on PTC with whole articles resampled (75 articles) | Sect. 5.2 |
| `label_mapping.csv` | Every gold technique of every dataset and its coarse category | Table 6 (PTC) |

`fig3_categories` in `results/figures/` is Fig. 1 of the paper. `fig1_detection` and `fig2_context`
are extra figures of the data in Tables 2 and 3.

## How the scores are computed

* **Techniques, end to end.** Techniques count only when the model predicts propaganda. Gold techniques of
  missed items stay in the evaluation, so they count as missed.
* **Names outside the list.** A predicted name is mapped to a gold label with the alias table in
  `evaluation/scoring.py`. A name that matches no gold label is left out of the F1 scores. Its share is in the
  column `names_outside_list_pct`. The PTC prompt defines obfuscation, which PTC does not annotate, so it is
  outside the list.
* **Majority label.** The most frequent label of the *development* set, given to every item. On the memes the
  training set would give another category (Manipulative wording instead of Attack on reputation). On the
  code-mixed set the two are equally frequent in the development set.
* **Category shares.** The denominator is all predicted categories, including names outside the six
  categories (row `invalid`). Fig. 1 does not show that row.
* **Intervals.** 95% bootstrap, 1,000 resamples of items, no adjustment for multiple comparisons
  (seed 0 in `evaluate.py`, seed 1 in `sig_tests.py`). `article_bootstrap.py` resamples whole articles
  (10,000 resamples, seed 0). `significant` = the interval of the F1 difference excludes zero; the McNemar
  test in the same file compares the number of correct items, not F1.
* **Compute.** Seconds per item = wall time of the generation loop divided by the items; memory = peak
  allocated GPU memory in PyTorch.

## Notes on the released outputs

* `raw_response` is the model output. Runs of five or more words that repeat the dataset text are
  replaced by `[source text removed]`. The tables are the same with and without this step.
* `ptc_ctx_original.csv` is the conservative prompt. It uses 10 output tokens, and 100 for Llama-3.2-3B.
* Llama-3.2-3B often writes an explanation before its answer. With 10 tokens, 886 of its 2,925 answers ended
  before the 0 or 1. Its file was therefore made with `--ctx_tokens 100`; one answer is still unreadable.

<!-- ## Citation

```bibtex
@inproceedings{khoirom2027zeroshot,
  title     = {Detecting Propaganda with Open-Source LLMs: A Zero-Shot Benchmarking},
  author    = {Khoirom, Sanjoy and Khuraijam, Rupaban and Roy, Mridul Jyoti},
  booktitle = {Proceedings of the 13th International Conference on Mathematics and Computing (ICMC 2027)},
  series    = {Lecture Notes in Networks and Systems},
  publisher = {Springer},
  year      = {2027}
}
``` -->

## Licence

Code: MIT (see `LICENSE`). Model outputs in `results/`: CC BY 4.0. The datasets keep their own licences.
