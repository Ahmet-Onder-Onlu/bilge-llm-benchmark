"""Tokenizer analysis (CPU only): Turkish/English fertility, vocab composition, example segmentations.
Usage: python tokenizer_stats.py out.json model_id [model_id ...]
"""
import json
import os
import re
import sys
from pathlib import Path

DATA = Path(os.environ.get("BENCH_DATA", Path(__file__).resolve().parent.parent / "data"))
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
WORDS = ["Çekoslovakyalılaştıramadıklarımızdanmışsınız", "gidebileceklerdi", "İstanbul'dakilerin",
         "öğretmenlerimizden", "Afyonkarahisarlılaştıramadıklarımızdan", "kitaplarımızdakilerden",
         "yapamayacaklarımızdan", "Türkiye'nin", "güzelleştirilmiş", "çalışkanlığından",
         "anlayamadığımız", "değerlendirilebilecek", "egemenlik", "yapay zekâ", "Kıbrıs"]


def load(name, field):
    p = DATA / f"{name}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l)[field] for l in open(p, encoding="utf-8")]


def corpora():
    c = {
        "belebele_tr": sorted(set(load("belebele_tr", "passage"))),
        "belebele_en": sorted(set(load("belebele_en", "passage"))),
        "gsm8k_tr_q": load("gsm8k_tr", "question"),
        "gsm8k_en_q": load("gsm8k_en", "question"),
        "hellaswag_tr": load("hellaswag_tr", "context"),
        "turkish_mmlu": load("turkish_mmlu", "context"),
        "xnli_tr_premise": load("xnli_tr", "premise"),
    }
    fl = DATA / "flores_en_tr.jsonl"
    if fl.exists():
        c["flores_tr"] = load("flores_en_tr", "tr")
        c["flores_en"] = load("flores_en_tr", "en")
    return {k: v for k, v in c.items() if v}


def stats(encode, texts):
    toks = sum(len(encode(t)) for t in texts)
    words = sum(len(t.split()) for t in texts)
    chars = sum(len(t) for t in texts)
    return {"tokens": toks, "words": words, "chars": chars, "tokens_per_word": toks / words,
            "chars_per_token": chars / toks}


def main():
    out, models = sys.argv[1], sys.argv[2:]
    cs = corpora()
    res = {}
    import tiktoken
    for enc_name in ("cl100k_base", "o200k_base"):
        try:
            e = tiktoken.get_encoding(enc_name)
            res[f"tiktoken:{enc_name}"] = {"vocab_size": e.n_vocab,
                                           "corpora": {k: stats(e.encode, v) for k, v in cs.items()},
                                           "examples": {w: [e.decode([t]) for t in e.encode(w)] for w in WORDS}}
        except Exception as ex:
            print(enc_name, "failed", ex)
    from transformers import AutoTokenizer
    for m in models:
        try:
            tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
        except Exception as ex:
            print(m, "failed", repr(ex)[:200])
            continue
        vocab = tok.get_vocab()
        pieces = [tok.convert_tokens_to_string([t]) for t in vocab]
        tr_tokens = sum(1 for p in pieces if any(ch in TR_CHARS for ch in p))
        long_tr = sorted((p for p in pieces if any(ch in TR_CHARS for ch in p)), key=len, reverse=True)[:40]
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        res[m] = {
            "class": type(tok).__name__, "vocab_size": len(vocab),
            "bos": tok.bos_token, "eos": tok.eos_token, "pad": tok.pad_token,
            "model_max_length": tok.model_max_length if tok.model_max_length < 1e9 else None,
            "has_chat_template": bool(getattr(tok, "chat_template", None)),
            "vocab_with_turkish_chars": tr_tokens, "vocab_with_turkish_chars_frac": tr_tokens / len(vocab),
            "longest_turkish_tokens": long_tr,
            "corpora": {k: stats(enc, v) for k, v in cs.items()},
            "examples": {w: [tok.decode([t]) for t in enc(w)] for w in WORDS},
        }
        print(m, res[m]["vocab_size"], {k: round(v["tokens_per_word"], 3) for k, v in res[m]["corpora"].items()},
              flush=True)
    Path(out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
