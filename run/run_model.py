"""Run one model on every setting of the paper (zero-shot, greedy, float16).

Settings (in this order):
  ptc        PTC, sentence only (2,925 sentences), technique prompt
  ptc_ctx    PTC, sentence with its article (prompt chosen with --ctx)
  ptc_v1, ptc_v2   PTC, sentence only, reworded instructions (prompt sensitivity; not in the default list)
  arpro      ArPro dev, Arabic (672), coarse-category prompt
  memes      SemEval-2021 Task 6 dev, text only (63), coarse-category prompt
  codemix    Code-mixed English/Roman-Urdu dev (89), coarse-category prompt

Protocol:
  * prompts in prompts_ptc.py and prompts_coarse.py (plain-text copies in ../prompts)
  * Qwen and Llama: system message + user message (the sentence)
    Gemma and Phi:  one user message "<instruction>\n\nSentence to classify:\n<sentence>"
  * float16, greedy decoding, 100 new tokens (10 for the conservative context prompt, --ctx original)
  * attention "eager" for Gemma, Llama and Phi; library default for Qwen
  * the first technique in the answer is the predicted category
One parser for all models (it accepts the technique field as a list or a single string). Unparsed answers are kept and count as "not propaganda".

Usage:
  python run_model.py --model Qwen/Qwen2.5-7B-Instruct
  python run_model.py --model google/gemma-2-2b-it --check_only     # 20-item check only
Options: --ctx matched|original|both (default matched), --settings, --keep_weights
"""
import argparse, atexit, json, os, platform, re, shutil, sys, time
import pandas as pd, torch, transformers
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts_ptc as PP
import prompts_coarse as PC

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--settings", default="ptc,ptc_ctx,arpro,memes,codemix")
ap.add_argument("--ctx_tokens", type=int, default=10, help="output limit for the conservative context prompt")
ap.add_argument("--ctx", choices=["matched", "original", "both"], default="matched")
ap.add_argument("--data", default=os.path.join(HERE, "data"), help="folder written by data_prep/make_eval_sets.py")
ap.add_argument("--old_dir", default=os.path.join(HERE, "stored"), help="optional: earlier per-item results, for the 20-item check")
ap.add_argument("--out", default=os.path.join(HERE, "results"))
ap.add_argument("--check_n", type=int, default=20)
ap.add_argument("--check_only", action="store_true")
ap.add_argument("--limit", type=int, default=None, help="first N items per setting (testing only)")
ap.add_argument("--keep_weights", action="store_true", help="do not delete the downloaded weights at the end")
a = ap.parse_args()

NAME = a.model
SLUG = NAME.split("/")[-1]
FAMILY = ("gemma" if "gemma" in NAME.lower() else "phi" if "phi" in NAME.lower()
          else "qwen" if "qwen" in NAME.lower() else "llama")
OLDKEY = {"gemma-2-2b-it": "gemma2_2b", "gemma-2-9b-it": "gemma2_9b", "Phi-3-mini-4k-instruct": "phi3_mini",
          "Phi-3.5-mini-instruct": "phi35_mini", "Phi-4-mini-instruct": "phi4_mini", "Qwen2.5-1.5B-Instruct": "qwen25_15b",
          "Qwen2.5-3B-Instruct": "qwen25_3b", "Qwen2.5-7B-Instruct": "qwen25_7b", "Llama-3.2-3B-Instruct": "llama32_3b",
          "Llama-3.1-8B-Instruct": "llama31_8b"}.get(SLUG)
OUT = os.path.join(a.out, SLUG); os.makedirs(OUT, exist_ok=True)

# ---------- one run per model at a time ----------
lock = os.path.join(OUT, ".lock")
if os.path.exists(lock):
    try:
        pid = int(open(lock).read()); os.kill(pid, 0)
        sys.exit(f"{SLUG} is already running as process {pid}. Not starting a second copy.")
    except (ValueError, ProcessLookupError, PermissionError):
        pass
open(lock, "w").write(str(os.getpid())); atexit.register(lambda: os.path.exists(lock) and os.remove(lock))

# ---------- data ----------
def load_ptc():
    s = pd.read_csv(os.path.join(a.data, "ptc_dev_sentences.csv"))
    art = pd.read_json(os.path.join(a.data, "ptc_dev_articles.json"))
    norm = lambda x: re.sub(r"\D", "", str(x))
    arts = {norm(i): t for i, t in zip(art["article_id"], art["article"])}
    s["article_text"] = s["article_id"].map(lambda x: arts.get(norm(x), ""))
    assert len(s) == 2925 and int(s["propaganda"].sum()) == 759, "unexpected PTC evaluation set"
    s.insert(0, "id", range(len(s)))
    return s
def load_coarse(name):
    d = pd.read_csv(os.path.join(a.data, f"{name}.csv"))
    assert len(d) == {"arpro": 672, "memes": 63, "codemix": 89}[name]
    return d

# ---------- prompts ----------
def messages(instruction, user_text):
    if FAMILY in ("qwen", "llama"):
        return [{"role": "system", "content": instruction}, {"role": "user", "content": user_text}]
    return [{"role": "user", "content": f"{instruction}\n\nSentence to classify:\n{user_text}"}]

# ---------- parsing (one rule for all models) ----------
def parse_json(resp):
    try:
        r = re.sub(r"```json\s*", "", str(resp).strip(), flags=re.IGNORECASE); r = re.sub(r"```\s*", "", r)
        m = re.search(r"\{.*\}", r, re.DOTALL)
        if not m: return None
        d = json.loads(m.group(0))
        if "is_propaganda" not in d or "detected_techniques" not in d or d["is_propaganda"] not in [0, 1]: return None
        t = d["detected_techniques"]
        if isinstance(t, str): t = [t]
        if not isinstance(t, list): return None
        return int(d["is_propaganda"]), [x.strip() for x in t if isinstance(x, str) and x.strip()]
    except Exception:
        return None
def parse_digit(raw):
    t = str(raw or "").strip()
    if not t: return None
    c = re.sub(r"[^0-9]", "", t)
    if c in {"0", "1"}: return int(c), []
    m = re.search(r"\b[01]\b", t)
    return (int(m.group(0)), []) if m else None

# ---------- model ----------
def run_info_update(**kw):
    p = os.path.join(OUT, "run_info.json")
    info = json.load(open(p)) if os.path.exists(p) else {}
    if "settings_done" in kw:              # keep the records of earlier runs of this model
        old = {d["setting"]: d for d in info.get("settings_done", [])}
        old.update({d["setting"]: d for d in kw["settings_done"]}); kw["settings_done"] = list(old.values())
    info.update(kw); json.dump(info, open(p, "w"), indent=1)

free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
print(f"[{SLUG}] free disk: {free_gb:.1f} GB", flush=True)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(NAME, trust_remote_code=(FAMILY == "qwen"))
kw = dict(dtype=torch.float16, device_map="cuda:0")
if FAMILY != "qwen": kw["attn_implementation"] = "eager"
model = AutoModelForCausalLM.from_pretrained(NAME, **kw).eval()
load_s = time.time() - t0
run_info_update(model=NAME, family=FAMILY, dtype="float16", decoding="greedy", load_seconds=round(load_s, 1),
                gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
                cuda=torch.version.cuda, python=platform.python_version(), ctx_prompt=a.ctx)
window = getattr(model.config, "max_position_embeddings", 4096)

def generate(msgs, max_new):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id or tok.pad_token_id)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def article_window(sentence, article, max_tokens):
    """Keep the whole article if it fits,
    otherwise a window centred on the target sentence (or the start if the sentence is not found)."""
    ids = tok.encode(article, add_special_tokens=False)
    if len(ids) <= max_tokens: return article
    i = article.find(sentence)
    if i == -1: return tok.decode(ids[:max_tokens], skip_special_tokens=True)
    half = len(article) * (max_tokens / len(ids)) / 2
    return article[max(0, int(i - half)):min(len(article), int(i + len(sentence) + half))]

# ---------- settings ----------
def build(setting):
    """Return (dataframe, function(row) -> (raw, parsed))."""
    if setting == "ptc":
        df = load_ptc()
        return df, lambda r: (lambda raw: (raw, parse_json(raw)))(generate(messages(PP.SYSTEM_PROMPT, str(r["sentence"])), 100))
    if setting in PP.VARIANTS:          # prompt-sensitivity runs: same layout and parser as "ptc"
        df = load_ptc(); sp = PP.VARIANTS[setting]
        return df, lambda r: (lambda raw: (raw, parse_json(raw)))(generate(messages(sp, str(r["sentence"])), 100))
    if setting == "ptc_ctx_matched":
        df = load_ptc(); max_art = window - 200 - len(tok.encode(PP.SYSTEM_PROMPT, add_special_tokens=False))
        def f(r):
            s = str(r["sentence"]); ctx = article_window(s, str(r["article_text"]).strip(), max_art)
            # Same instruction, output format and message layout as the sentence-only run;
            # the only addition is the article, placed before the sentence.
            body = ("Article context (use it only to understand the sentence; classify only the sentence):\n"
                    f"{ctx}\n\nSentence to classify:\n{s}")
            if FAMILY in ("qwen", "llama"):
                msgs = [{"role": "system", "content": PP.SYSTEM_PROMPT}, {"role": "user", "content": body}]
            else:
                msgs = [{"role": "user", "content": f"{PP.SYSTEM_PROMPT}\n\n{body}"}]
            raw = generate(msgs, 100); return raw, parse_json(raw)
        return df, f
    if setting == "ptc_ctx_original":
        df = load_ptc(); max_art = window - 200
        def f(r):
            s = str(r["sentence"]); ctx = article_window(s, str(r["article_text"]).strip(), max_art)
            raw = generate([{"role": "user", "content": PP.ctx_prompt(s, ctx)}], a.ctx_tokens); return raw, parse_digit(raw)
        return df, f
    df = load_coarse(setting)
    return df, lambda r: (lambda raw: (raw, parse_json(raw)))(generate(messages(PC.SYSTEM_PROMPT, str(r["sentence"])), 100))

OLDFILE = {"ptc": "Final PTC Without Context/{k}_merged_results.csv", "arpro": "Final Arabic/{k}_merged_results.csv",
           "memes": "Final Meme/{k}_merged_results.csv", "codemix": "Final Codemix/{k}_merged_results.csv"}

def check(setting, df, fn):
    """Rerun the first N items and compare with the stored answers (where a stored file exists)."""
    if setting not in OLDFILE or OLDKEY is None: return None
    path = os.path.join(a.old_dir, OLDFILE[setting].format(k=OLDKEY))
    if not os.path.exists(path): return None
    old = pd.read_csv(path)[f"{OLDKEY}_prediction"]
    agree = n = 0
    for _, r in df.head(a.check_n).iterrows():
        _, p = fn(r); new = p[0] if p else 0
        o = old.iloc[int(r["id"])]; o = 0 if pd.isna(o) else int(o)
        agree += int(new == o); n += 1
    res = dict(setting=setting, items=n, same_answer=agree, agreement=round(agree / n, 3))
    print(f"[{SLUG}] check {setting}: {agree}/{n} answers identical to the stored run", flush=True)
    return res

settings = []
for s in a.settings.split(","):
    if s == "ptc_ctx": settings += {"matched": ["ptc_ctx_matched"], "original": ["ptc_ctx_original"],
                                    "both": ["ptc_ctx_matched", "ptc_ctx_original"]}[a.ctx]
    else: settings.append(s)

checks = []
for s in settings:
    df, fn = build(s); c = check(s, df, fn)
    if c: checks.append(c)
run_info_update(check_vs_stored=checks)
if a.check_only: sys.exit(0)

summary = []
for s in settings:
    df, fn = build(s)
    if a.limit: df = df.head(a.limit)
    outf = os.path.join(OUT, f"{s}.csv")
    done = set(pd.read_csv(outf)["id"]) if os.path.exists(outf) else set()
    todo = df[~df["id"].isin(done)]
    torch.cuda.reset_peak_memory_stats(); ts = time.time(); flagged = 0
    bar = tqdm(total=len(df), initial=len(df) - len(todo), desc=f"{SLUG} | {s}", unit="item", dynamic_ncols=True)
    for _, r in todo.iterrows():
        raw, p = fn(r)
        pred = p[0] if p else 0; techs = p[1] if p else []
        pd.DataFrame([dict(id=int(r["id"]), gold=int(r["propaganda"]), prediction=pred, parsed=p is not None,
                           category=(techs[0] if techs else ""), techniques="|".join(techs), raw_response=raw)]
                     ).to_csv(outf, mode="a", header=not os.path.exists(outf), index=False)
        flagged += pred; bar.update(1); bar.set_postfix(flagged=flagged)
    bar.close()
    secs = time.time() - ts
    res = pd.read_csv(outf)
    y, p = res["gold"], res["prediction"]
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn_ = int(((p == 0) & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn_) if tp + fn_ else 0
    summary.append(dict(setting=s, n=len(res), unparsed=int((~res["parsed"]).sum()), P=round(P, 4), R=round(R, 4),
                        F1=round(2 * P * R / (P + R), 4) if P + R else 0.0,
                        seconds_per_item=round(secs / max(1, len(todo)), 3) if len(todo) else None,
                        peak_gpu_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2)))
    print(f"[{SLUG}] {summary[-1]}", flush=True)
    run_info_update(settings_done=summary)

# ---------- free the disk ----------
del model; torch.cuda.empty_cache()
if not a.keep_weights and not a.limit:
    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        revs = [rv.commit_hash for repo in cache.repos if repo.repo_id == NAME for rv in repo.revisions]
        if revs:
            st = cache.delete_revisions(*revs); print(f"[{SLUG}] deleting cached weights: {st.expected_freed_size_str}"); st.execute()
    except Exception as e:
        print(f"[{SLUG}] could not delete cached weights: {e}")
print(f"[{SLUG}] finished in {(time.time() - t0) / 60:.1f} min", flush=True)
