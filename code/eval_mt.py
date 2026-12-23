"""Machine-translation benchmark (EN->TR and TR->EN) for ~27B instruction models, vLLM BF16, greedy.

Prompt for every model is the one on the Bilge-gemma3-27b-translate model card:
  system: "You are a helpful assistant."
  user:   "Translate the following segment into {Turkish|English}, without additional explanation.\n{src}"
TranslateGemma has its own structured chat template; it gets that template (its documented interface).
Sets: FLORES+ devtest (1012, EN->TR and TR->EN), EA-MT-1375 (entity-aware, EN->TR).
Metrics here: BLEU, chrF++ (sacrebleu), M-ETA (entity name accuracy). COMET is computed by score_comet.py.
"""
import argparse
import json
import os
import time
from pathlib import Path

DATA = Path(os.environ.get("BENCH_DATA", Path(__file__).resolve().parent.parent / "data"))
SYSTEM = "You are a helpful assistant."
LANG = {"tr": "Turkish", "en": "English"}


def load(name):
    p = DATA / f"{name}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def messages(src, tgt, src_lang, translategemma):
    if translategemma:
        return [{"role": "user", "content": [{"type": "text", "source_lang_code": src_lang,
                                               "target_lang_code": tgt, "text": src}]}]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Translate the following segment into {LANG[tgt]}, without additional explanation.\n{src}"}]


def clean(text):
    t = text.strip()
    for tag in ("<end_of_turn>", "<|im_end|>"):
        t = t.replace(tag, "")
    if "</think>" in t:
        t = t.split("</think>")[-1]
    return t.strip().strip('"').strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()
    import sacrebleu
    from vllm import LLM, SamplingParams
    from transformers import AutoConfig

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tg = "translategemma" in args.model.lower()
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    kw = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if getattr(cfg, "vision_config", None) is not None else {}
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, max_model_len=args.max_model_len,
              gpu_memory_utilization=0.92, trust_remote_code=True, **kw)
    sp = SamplingParams(temperature=0.0, max_tokens=512)
    tmpl_kw = {"enable_thinking": False}  # Qwen3.5: no reasoning trace; ignored by other templates

    flores = load("flores_en_tr")
    wmt = load("wmt18_en_tr")
    eamt = load("eamt_en_tr")
    jobs = []
    if wmt:
        jobs.append(("wmt18_en2tr", [r["en"] for r in wmt], [r["tr"] for r in wmt], "en", "tr", None))
        jobs.append(("wmt18_tr2en", [r["tr"] for r in wmt], [r["en"] for r in wmt], "tr", "en", None))
    if flores:
        jobs.append(("flores_en2tr", [r["en"] for r in flores], [r["tr"] for r in flores], "en", "tr", None))
        jobs.append(("flores_tr2en", [r["tr"] for r in flores], [r["en"] for r in flores], "tr", "en", None))
    jobs.append(("eamt_en2tr", [r["src"] for r in eamt], [r["refs"][0] for r in eamt], "en", "tr", eamt))

    summary = {"model": args.model, "results": {}}
    for name, srcs, refs, sl, tl, meta in jobs:
        convs = [messages(s, tl, sl, tg) for s in srcs]
        t0 = time.time()
        try:
            outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs=tmpl_kw)
        except Exception as e:  # template without system role support etc.
            print("[mt] chat failed, retry without system:", repr(e)[:200], flush=True)
            convs = [[m for m in c if m["role"] != "system"] for c in convs]
            outs = llm.chat(convs, sp, use_tqdm=False, chat_template_kwargs=tmpl_kw)
        dt = time.time() - t0
        hyps = [clean(o.outputs[0].text) for o in outs]
        gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="13a").score
        chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
        r = {"n": len(srcs), "bleu": bleu, "chrf++": chrf, "seconds": dt, "gen_tokens": gen_tokens}
        if meta is not None:
            hits = [any(tr_lower(m) in tr_lower(h) for m in row["mentions"]) for row, h in zip(meta, hyps)]
            r["m_eta"] = 100 * sum(hits) / len(hits)
            # multi-reference BLEU / chrF over all references available
            maxref = max(len(row["refs"]) for row in meta)
            refsets = [[row["refs"][i] if i < len(row["refs"]) else row["refs"][0] for row in meta] for i in range(maxref)]
            r["bleu_multiref"] = sacrebleu.corpus_bleu(hyps, refsets).score
            r["chrf++_multiref"] = sacrebleu.corpus_chrf(hyps, refsets, word_order=2).score
        with open(out / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
            for i, (s, h, ref) in enumerate(zip(srcs, hyps, refs)):
                row = {"i": i, "src": s, "hyp": h, "ref": ref}
                if meta is not None:
                    row["mentions"] = meta[i]["mentions"]
                    row["refs"] = meta[i]["refs"]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["results"][name] = r
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        print(name, json.dumps(r), flush=True)
    print("[mt] done", flush=True)


if __name__ == "__main__":
    main()
