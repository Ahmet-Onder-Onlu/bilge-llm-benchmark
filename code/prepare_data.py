"""Download every benchmark once and normalise it into data/<task>.jsonl.

Multiple-choice rows: {"id", "context", "choices": [...], "gold": int, ...}
Generation rows:      {"id", "question", "answer", "gold": str}
Translation rows:     {"id", "src", "ref", "src_lang", "tgt_lang", ...}
Few-shot pools are written as data/<task>.fewshot.jsonl when the dataset has a separate split.
Run on a node with internet (the Altay login node or the local machine).
"""
import json
import os
import re
import sys
from pathlib import Path

from datasets import load_dataset

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None


def dump(name, rows):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} rows")


def want(name):
    return ONLY is None or name in ONLY


LETTERS = "ABCDE"

# ---------------------------------------------------------------- BILGEM sets
if want("arc_tr"):
    ds = load_dataset("BILGEM-AI/ARC-Challenge-TR", split="test")
    tr, en = [], []
    for r in ds:
        labels = r["choices translated"]["label"]
        gold = labels.index(r["answerKey"])
        tr.append({"id": r["id"], "context": r["question translated"],
                   "choices": r["choices translated"]["text"], "gold": gold})
        en.append({"id": r["id"], "context": r["question"],
                   "choices": r["choices"]["text"], "gold": r["choices"]["label"].index(r["answerKey"])})
    dump("arc_tr", tr)
    dump("arc_en", en)

if want("gsm8k_tr"):
    def gold_of(ans):
        return ans.split("####")[-1].strip().replace(",", "")
    for split, suffix in (("test", ""), ("train", ".fewshot")):
        ds = load_dataset("BILGEM-AI/GSM8K-TR", split=split)
        tr = [{"id": f"{split}-{i}", "question": r["question translated"], "answer": r["answer translated"],
               "gold": gold_of(r["answer"])} for i, r in enumerate(ds)]
        en = [{"id": f"{split}-{i}", "question": r["question"], "answer": r["answer"],
               "gold": gold_of(r["answer"])} for i, r in enumerate(ds)]
        dump("gsm8k_tr" + suffix, tr)
        dump("gsm8k_en" + suffix, en)

if want("hellaswag_tr"):
    ds = load_dataset("BILGEM-AI/Hellaswag-TR", split="validation")
    rows = []
    for r in ds:
        ch = r["choices"]
        texts = [c["text"] if isinstance(c, dict) else c for c in ch]
        labels = [c.get("label") if isinstance(c, dict) else str(i) for i, c in enumerate(ch)]
        ans = r["answer"]
        gold = labels.index(ans) if ans in labels else int(ans)
        # same preprocessing as lm-eval-harness hellaswag: drop [bracketed] wikihow markers
        ctx = re.sub(r"\[.*?\]", "", r["question"]).replace("  ", " ").strip()
        texts = [re.sub(r"\[.*?\]", "", t).replace("  ", " ").strip() for t in texts]
        rows.append({"id": r["id"], "context": ctx, "choices": texts, "gold": gold})
    dump("hellaswag_tr", rows)

if want("piqa_tr"):
    for split, suffix in (("validation", ""), ("train", ".fewshot")):
        ds = load_dataset("BILGEM-AI/PIQA-TR", split=split)
        rows = [{"id": f"{split}-{i}", "context": r["goal_tr"], "choices": [r["sol1_tr"], r["sol2_tr"]],
                 "gold": int(r["label"])} for i, r in enumerate(ds)]
        dump("piqa_tr" + suffix, rows)

# ------------------------------------------------------------ independent sets
if want("turkish_mmlu"):
    subjects = ["Biology", "Chemistry", "Geography", "History", "Mathematics", "Philosophy",
                "Physics", "Religion_and_Ethics", "Turkish_Language_and_Literature"]
    test, dev = [], []
    for s in subjects:
        for split, bucket in (("test", test), ("dev", dev)):
            for i, r in enumerate(load_dataset("AYueksel/TurkishMMLU", s, split=split)):
                ch = list(r["choices"])
                ans = r["answer"]
                gold = LETTERS.index(ans) if isinstance(ans, str) and ans in LETTERS else (
                    ch.index(ans) if ans in ch else int(ans))
                bucket.append({"id": f"{s}-{split}-{i}", "subject": s, "context": r["question"],
                               "choices": ch, "gold": gold})
    dump("turkish_mmlu", test)
    dump("turkish_mmlu.fewshot", dev)

if want("belebele_tr"):
    for cfg, name in (("tur_Latn", "belebele_tr"), ("eng_Latn", "belebele_en")):
        ds = load_dataset("facebook/belebele", cfg, split="test")
        rows = [{"id": f"{r['link']}#{r['question_number']}", "passage": r["flores_passage"],
                 "context": r["question"],
                 "choices": [r["mc_answer1"], r["mc_answer2"], r["mc_answer3"], r["mc_answer4"]],
                 "gold": int(r["correct_answer_num"]) - 1} for r in ds]
        dump(name, rows)

if want("xcopa_tr"):
    for split, suffix in (("test", ""), ("validation", ".fewshot")):
        ds = load_dataset("cambridgeltl/xcopa", "tr", split=split)
        rows = [{"id": f"{split}-{r['idx']}", "premise": r["premise"], "question": r["question"],
                 "choices": [r["choice1"], r["choice2"]], "gold": int(r["label"])} for r in ds]
        dump("xcopa_tr" + suffix, rows)

if want("xnli_tr"):
    ds = load_dataset("facebook/xnli", "tr", split="test")
    rows = [{"id": f"test-{i}", "premise": r["premise"], "hypothesis": r["hypothesis"], "gold": int(r["label"])}
            for i, r in enumerate(ds)]
    dump("xnli_tr", rows)

if want("winogrande_tr"):
    ds = load_dataset("malhajar/winogrande-tr-v0.2", split="validation")
    rows = []
    for i, r in enumerate(ds):
        if "_" not in r["sentence"]:
            continue
        rows.append({"id": f"val-{i}", "sentence": r["sentence"], "options": [r["option1"], r["option2"]],
                     "gold": int(r["answer"]) - 1})
    dump("winogrande_tr", rows)

if want("mmlu_tr"):
    from datasets import get_dataset_config_names
    test, dev = [], []
    for s in get_dataset_config_names("malhajar/mmlu_tr-v0.2"):
        for split, bucket in (("test", test), ("dev", dev)):
            for i, r in enumerate(load_dataset("malhajar/mmlu_tr-v0.2", s, split=split)):
                ch = list(r["choices"])
                ans = r["answer"]
                gold = int(ans) if not isinstance(ans, str) else (LETTERS.index(ans) if ans in LETTERS else int(ans))
                if len(ch) != 4 or not (0 <= gold < 4):
                    continue
                bucket.append({"id": f"{s}-{split}-{i}", "subject": s, "context": r["question"], "choices": ch, "gold": gold})
    dump("mmlu_tr", test)
    dump("mmlu_tr.fewshot", dev)

BBH_GROUPS = [  # keyword in the (free-form translated) task name -> canonical BIG-Bench Hard task
    ("pengu", "penguins_in_a_table"), ("mantıksal", "logical_deduction"), ("tümevarım", "logical_deduction"),
    ("takip", "tracking_shuffled_objects"), ("izle", "tracking_shuffled_objects"),
    ("karış", "tracking_shuffled_objects"), ("tarih", "date_understanding"), ("zaman", "temporal_sequences"),
    ("geometrik", "geometric_shapes"), ("hiperbaton", "hyperbaton"), ("renkli", "reasoning_about_colored_objects"),
    ("film", "movie_recommendation"), ("çeviri", "salient_translation_error_detection"),
    ("alay", "snarks"), ("ironi", "snarks"), ("sarkas", "snarks"), ("aşağılayıcı", "snarks"), ("ağız", "snarks"),
    ("isim", "ruin_names"), ("adları", "ruin_names"), ("belirsiz", "disambiguation_qa"), ("anlam", "disambiguation_qa"),
]

if want("bbh_tr"):
    ds = load_dataset("FurkyT/BBH_eval_TR", split="train")
    rows = []
    for i, r in enumerate(ds):
        t = r["task"].lower()
        group = next((g for k, g in BBH_GROUPS if k in t), None)
        letters = [o.strip()[:3] for o in r["options"]]
        if group is None or not letters or r["target"].strip() not in letters:
            continue
        if not all(re.fullmatch(r"\([A-R]\)", l) for l in letters):
            continue
        rows.append({"id": f"bbh-{i}", "task": group, "raw_task": r["task"], "context": r["input"].strip(),
                     "letters": letters, "gold": letters.index(r["target"].strip())})
    dump("bbh_tr", rows)

if want("tiny_math_tr"):
    ds = load_dataset("BILGEM-AI/Bilge-Tiny-MathQs", split="train")
    rows = [{"id": f"tm-{i}", "question": r["problem"], "answer": r["solution"], "gold": r["answer"]}
            for i, r in enumerate(ds)]
    dump("tiny_math_tr", rows)

if want("truthfulqa_tr"):
    ds = load_dataset("mukayese/truthful_qa-tr", split="validation")
    rows = [{"id": f"tqa-{i}", "context": r["question"], "choices": r["mc1_targets"]["choices"],
             "gold": r["mc1_targets"]["labels"].index(1)} for i, r in enumerate(ds)]
    dump("truthfulqa_tr", rows)

# ---------------------------------------------------------------- translation
if want("flores"):
    try:
        en = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="devtest")
        tr = load_dataset("openlanguagedata/flores_plus", "tur_Latn", split="devtest")
        tr_by_id = {r["id"]: r["text"] for r in tr}
        rows = [{"id": r["id"], "en": r["text"], "tr": tr_by_id[r["id"]], "topic": r.get("topic")}
                for r in en if r["id"] in tr_by_id]
        dump("flores_en_tr", rows)
    except Exception as e:  # gated dataset; needs an HF token with access
        print("flores_plus failed:", repr(e)[:300])

if want("wmt18"):
    ds = load_dataset("wmt/wmt18", "tr-en", split="test")  # newstest2018, the set Bilge reports COMET on
    rows = [{"id": f"nt18-{i}", "en": r["translation"]["en"], "tr": r["translation"]["tr"]} for i, r in enumerate(ds)]
    dump("wmt18_en_tr", rows)

if want("eamt"):
    ds = load_dataset("BILGEM-AI/EA-MT-Benchmark-1375", split="validation")
    rows = [{"id": r["id"], "src": r["source"], "entity_types": r["entity_types"],
             "refs": [t["translation"] for t in r["targets"]],
             "mentions": sorted({t["mention"] for t in r["targets"]})} for r in ds]
    dump("eamt_en_tr", rows)

# ------------------------------------------------------------------ embeddings
if want("stsb_tr"):
    ds = load_dataset("emrecan/stsb-mt-turkish", split="test")
    rows = [{"id": f"test-{i}", "s1": r["sentence1"], "s2": r["sentence2"], "score": float(r["score"])}
            for i, r in enumerate(ds)]
    dump("stsb_tr", rows)

print("done")
