"""Scoring helpers for "Detecting Propaganda with Open-Source LLMs: A Zero-Shot Benchmarking" (ICMC 2027).

Contents: the technique inventory of each dataset (C1 = PTC, C2 = SemEval-2021 Task 6 memes,
C3 = code-mixed English-Roman Urdu, C4 = ArPro), the mapping of each technique to the six coarse
categories, the JSON answer parser, the mapping of model technique names to gold labels, and
micro/macro multi-label scoring.
"""
import ast
import json
import re
import unicodedata
from collections import Counter

COARSE_CATEGORIES = ["Attack_on_Reputation", "Justification", "Simplification",
                     "Distraction", "Call", "Manipulative_Wording"]

# ============================================================================
# 1. TECHNIQUE NAMES: name used by the models -> gold label of the dataset
# ============================================================================

INVENTORY = {
    # C1: names scored against PTC's 14 gold labels. The PTC prompt defines 17 techniques: the names
    # below without "straw man", plus "obfuscation/intentional vagueness/confusion". Obfuscation is not
    # among PTC's gold labels, so a predicted obfuscation counts as a name outside the list. "straw man"
    # is not defined in the prompt; it is kept here because PTC merges it with whataboutism and red herring.
    "C1": [
        ("loaded language", "Loaded_Language"),
        ("name calling or labeling", "Name_Calling,Labeling"),
        ("repetition", "Repetition"),
        ("exaggeration or minimization", "Exaggeration,Minimisation"),
        ("doubt", "Doubt"),
        ("appeal to fear/prejudice", "Appeal_to_fear-prejudice"),
        ("flag-waving", "Flag-Waving"),
        ("causal oversimplification", "Causal_Oversimplification"),
        ("slogans", "Slogans"),
        ("appeal to authority", "Appeal_to_Authority"),
        ("black-and-white fallacy", "Black-and-White_Fallacy"),
        ("thought-terminating cliche", "Thought-terminating_Cliches"),
        ("whataboutism", "Whataboutism,Straw_Men,Red_Herring"),
        ("reductio ad hitlerum", "Bandwagon,Reductio_ad_hitlerum"),
        ("red herring", "Whataboutism,Straw_Men,Red_Herring"),
        ("bandwagon", "Bandwagon,Reductio_ad_hitlerum"),
        ("straw man", "Whataboutism,Straw_Men,Red_Herring"),
    ],
    # C2 and C3: the same 20 techniques, identical prompt.
    "C2": [
        ("loaded language", "Loaded Language"),
        ("name calling or labeling", "Name calling/Labeling"),
        ("repetition", "Repetition"),
        ("exaggeration or minimization", "Exaggeration/Minimisation"),
        ("doubt", "Doubt"),
        ("appeal to fear/prejudice", "Appeal to fear/prejudice"),
        ("flag-waving", "Flag-waving"),
        ("causal oversimplification", "Causal Oversimplification"),
        ("slogans", "Slogans"),
        ("appeal to authority", "Appeal to authority"),
        ("black-and-white fallacy", "Black-and-white Fallacy/Dictatorship"),
        ("thought-terminating cliche", "Thought-terminating cliché"),
        ("whataboutism", "Whataboutism"),
        ("reductio ad hitlerum", "Reductio ad hitlerum"),
        ("red herring", "Presenting Irrelevant Data (Red Herring)"),
        ("bandwagon", "Bandwagon"),
        ("straw man", "Misrepresentation of Someone's Position (Straw Man)"),
        ("obfuscation/intentional vagueness/confusion", "Obfuscation, Intentional vagueness, Confusion"),
        ("smears", "Smears"),
        ("glittering generalities (virtue)", "Glittering generalities (Virtue)"),
    ],
    # C4: ArPro's 23 SemEval-2023 techniques.
    "C4": [
        ("loaded language", "Loaded_Language"),
        ("name calling or labeling", "Name_Calling-Labeling"),
        ("repetition", "Repetition"),
        ("exaggeration or minimization", "Exaggeration-Minimisation"),
        ("doubt", "Doubt"),
        ("appeal to fear/prejudice", "Appeal_to_Fear-Prejudice"),
        ("flag-waving", "Flag_Waving"),
        ("causal oversimplification", "Causal_Oversimplification"),
        ("slogans", "Slogans"),
        ("appeal to authority", "Appeal_to_Authority"),
        ("black-and-white fallacy", "False_Dilemma-No_Choice"),
        ("thought-terminating cliche", "Conversation_Killer"),
        ("whataboutism", "Whataboutism"),
        ("reductio ad hitlerum", "Guilt_by_Association"),
        ("red herring", "Red_Herring"),
        ("bandwagon", "Appeal_to_Popularity"),
        ("straw man", "Straw_Man"),
        ("obfuscation/intentional vagueness/confusion", "Obfuscation-Vagueness-Confusion"),
        ("smears", "Questioning_the_Reputation"),
        ("glittering generalities (virtue)", "Appeal_to_Values"),
        ("appeal to hypocrisy", "Appeal_to_Hypocrisy"),
        ("consequential oversimplification", "Consequential_Oversimplification"),
        ("appeal to time", "Appeal_to_Time"),
    ],
}
INVENTORY["C3"] = INVENTORY["C2"]

# Gold label -> coarse category (same mappings as the scripts in data_prep/).
_C1C = {"Loaded_Language": ["Manipulative_Wording"], "Repetition": ["Manipulative_Wording"],
        "Exaggeration,Minimisation": ["Manipulative_Wording"],
        "Name_Calling,Labeling": ["Attack_on_Reputation"], "Doubt": ["Attack_on_Reputation"],
        "Appeal_to_fear-prejudice": ["Justification"], "Flag-Waving": ["Justification"],
        "Appeal_to_Authority": ["Justification"],
        "Causal_Oversimplification": ["Simplification"], "Black-and-White_Fallacy": ["Simplification"],
        "Whataboutism,Straw_Men,Red_Herring": ["Distraction"],
        "Slogans": ["Call"], "Thought-terminating_Cliches": ["Call"],
        "Bandwagon,Reductio_ad_hitlerum": ["Justification", "Attack_on_Reputation"]}
_C2C = {"Appeal to authority": "Justification", "Appeal to fear/prejudice": "Justification",
        "Flag-waving": "Justification", "Glittering generalities (Virtue)": "Justification",
        "Bandwagon": "Justification", "Black-and-white Fallacy/Dictatorship": "Simplification",
        "Causal Oversimplification": "Simplification", "Doubt": "Attack_on_Reputation",
        "Name calling/Labeling": "Attack_on_Reputation", "Reductio ad hitlerum": "Attack_on_Reputation",
        "Smears": "Attack_on_Reputation",
        "Misrepresentation of Someone's Position (Straw Man)": "Distraction",
        "Presenting Irrelevant Data (Red Herring)": "Distraction", "Whataboutism": "Distraction",
        "Slogans": "Call", "Thought-terminating cliché": "Call",
        "Exaggeration/Minimisation": "Manipulative_Wording", "Loaded Language": "Manipulative_Wording",
        "Obfuscation, Intentional vagueness, Confusion": "Manipulative_Wording",
        "Repetition": "Manipulative_Wording"}
_C4C = {"Appeal_to_Time": "Call", "Conversation_Killer": "Call", "Slogans": "Call",
        "Red_Herring": "Distraction", "Straw_Man": "Distraction", "Whataboutism": "Distraction",
        "Appeal_to_Authority": "Justification", "Appeal_to_Fear-Prejudice": "Justification",
        "Appeal_to_Popularity": "Justification", "Appeal_to_Values": "Justification",
        "Flag_Waving": "Justification", "Exaggeration-Minimisation": "Manipulative_Wording",
        "Loaded_Language": "Manipulative_Wording", "Obfuscation-Vagueness-Confusion": "Manipulative_Wording",
        "Repetition": "Manipulative_Wording", "Appeal_to_Hypocrisy": "Attack_on_Reputation",
        "Doubt": "Attack_on_Reputation", "Guilt_by_Association": "Attack_on_Reputation",
        "Name_Calling-Labeling": "Attack_on_Reputation",
        "Questioning_the_Reputation": "Attack_on_Reputation",
        "Causal_Oversimplification": "Simplification",
        "Consequential_Oversimplification": "Simplification",
        "False_Dilemma-No_Choice": "Simplification"}
COARSE_OF = {"C1": _C1C,
             "C2": {k: [v] for k, v in _C2C.items()},
             "C3": {k: [v] for k, v in _C2C.items()},
             "C4": {k: [v] for k, v in _C4C.items()}}

# Extra spellings models produce (e.g. Qwen2.5 writes "loaded_language", "name_calling").
EXTRA_ALIASES = {
    "name calling or labeling": ["name calling", "labeling", "labelling", "name calling labeling",
                                 "name calling labelling", "name calling or labelling"],
    "exaggeration or minimization": ["exaggeration", "minimization", "minimisation",
                                     "exaggeration minimization", "exaggeration minimisation",
                                     "exaggeration or minimisation"],
    "appeal to fear/prejudice": ["appeal to fear", "appeal to prejudice", "fear prejudice",
                                 "appeal to fear or prejudice"],
    "flag-waving": ["flagwaving"],
    "black-and-white fallacy": ["black and white", "black and white fallacy dictatorship",
                                "false dilemma", "false dilemma no choice", "dictatorship"],
    "thought-terminating cliche": ["thought terminating cliches", "thought terminating",
                                   "conversation killer"],
    "straw man": ["straw men", "strawman", "misrepresentation of someone s position",
                  "misrepresentation of someone s position straw man"],
    "red herring": ["presenting irrelevant data", "presenting irrelevant data red herring"],
    "reductio ad hitlerum": ["reductio", "guilt by association"],
    "obfuscation/intentional vagueness/confusion": ["obfuscation", "intentional vagueness", "vagueness",
                                                    "obfuscation intentional vagueness confusion",
                                                    "obfuscation vagueness confusion"],
    "glittering generalities (virtue)": ["glittering generalities", "virtue", "appeal to values"],
    "smears": ["smear", "questioning the reputation"],
    "slogans": ["slogan"],
    "bandwagon": ["appeal to popularity"],
    "appeal to hypocrisy": ["hypocrisy", "tu quoque"],
    "consequential oversimplification": ["slippery slope"],
}


def norm(s):
    """Lower-case, strip accents and punctuation, collapse spaces."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"[_\-/,()\"'.:;]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def alias_table(corpus):
    table = {}
    for name, gold in INVENTORY[corpus]:
        for a in [name, gold] + EXTRA_ALIASES.get(name, []):
            key = norm(a)
            if table.get(key, gold) != gold:
                raise ValueError(f"{corpus}: alias '{a}' maps to two labels")
            table[key] = gold
    return table


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_response(raw):
    """Return (is_propaganda or None, technique list, status)."""
    s = raw or ""
    leaked = "<think>" in s.lower()
    s = _THINK.sub("", s)
    if "<think>" in s.lower():
        return None, [], "thinking_truncated"
    s = re.sub(r"```(?:json)?", "", s)
    candidates = re.findall(r"\{[^{}]*\}", s)
    if not candidates:
        return None, [], "no_json"
    data = None
    for c in reversed(candidates):
        for loader in (json.loads, ast.literal_eval):
            try:
                d = loader(c)
            except Exception:
                continue
            if isinstance(d, dict) and "is_propaganda" in d and "detected_techniques" in d:
                data = d
                break
        if data is not None:
            break
    if data is None:
        return None, [], "bad_json"
    flag = data["is_propaganda"]
    if isinstance(flag, str):
        flag = flag.strip().lower()
        flag = {"1": 1, "0": 0, "true": 1, "false": 0, "yes": 1, "no": 0}.get(flag)
    elif isinstance(flag, bool):
        flag = int(flag)
    if flag not in (0, 1):
        return None, [], "bad_flag"
    techs = data["detected_techniques"]
    if isinstance(techs, str):
        techs = [techs] if techs.strip() else []
    if not isinstance(techs, list):
        return flag, [], "bad_list"
    techs = [str(t).strip() for t in techs if str(t).strip()]
    return flag, techs, ("ok_thinking_leak" if leaked else "ok")


def map_techniques(corpus, techs, _cache={}):
    """Model technique names -> (gold labels, names not in this corpus's inventory)."""
    if corpus not in _cache:
        _cache[corpus] = alias_table(corpus)
    table, gold, oov = _cache[corpus], [], []
    for t in techs:
        g = table.get(norm(t))
        if g is None:
            oov.append(t)
        elif g not in gold:
            gold.append(g)
    return sorted(gold), oov


# ============================================================================
# 2. SCORES: precision, recall, F1 per label; micro and macro
# ============================================================================

def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _multilabel(gold_sets, pred_sets, labels):
    """Micro over all labels (false positives on absent labels count);
    macro over labels that occur in the gold (support > 0)."""
    per = {}
    TP = FP = FN = 0
    for lab in labels:
        tp = sum(1 for g, p in zip(gold_sets, pred_sets) if lab in g and lab in p)
        fp = sum(1 for g, p in zip(gold_sets, pred_sets) if lab not in g and lab in p)
        fn = sum(1 for g, p in zip(gold_sets, pred_sets) if lab in g and lab not in p)
        sup = tp + fn
        per[lab] = dict(zip(("precision", "recall", "f1"), _prf(tp, fp, fn)), support=sup,
                        predicted=tp + fp)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    mp, mr, mf = _prf(TP, FP, FN)
    present = [l for l in labels if per[l]["support"] > 0]
    macro = {k: sum(per[l][k] for l in present) / len(present) for k in ("precision", "recall", "f1")}
    return {"micro": {"precision": mp, "recall": mr, "f1": mf},
            "macro_over_present": macro, "labels_present": len(present), "per_label": per}


