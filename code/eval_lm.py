"""Turkish LM benchmark runner on vLLM (BF16, no quantisation).

Every model sees byte-identical prompts. Multiple-choice tasks are scored by log-likelihood
exactly as lm-evaluation-harness does it:
  * context and continuation are tokenised as enc(context) and enc(context + continuation)[len(enc(context)):],
    a trailing space of the context is moved to the continuation;
  * acc      = argmax of summed continuation log-prob,
  * acc_norm = argmax of log-prob / len(continuation in characters).
Generative tasks (GSM8K) are greedy with a fixed stop list.
Few-shot exemplars are sampled once with a fixed seed and are the same for every model.
All per-item predictions are written to <out>/<task>.preds.jsonl.

Usage: python eval_lm.py --model <hf id> --out results/<tag>/lm --tasks all
"""
import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

DATA = Path(os.environ.get("BENCH_DATA", Path(__file__).resolve().parent.parent / "data"))
SEED = 1234
LETTERS = "ABCDE"


def load(name):
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def sample_shots(pool, k, exclude_id=None, rng=None):
    cand = [p for p in pool if p.get("id") != exclude_id]
    # MMLU-TR dev has only 4 items for 8 subjects: use all available (identical for every model)
    return rng.sample(cand, min(k, len(cand)))


# --------------------------------------------------------------------- task specs
# Each MC builder returns a list of requests: (doc_id, gold, [(context, continuation), ...], meta)

def mc_qa(rows, pool, k, q_word, a_word, fewshot_from_self):
    """ARC / PIQA style: 'Soru: ...\nCevap: <choice text>'."""
    rng = random.Random(SEED)
    out = []
    for r in rows:
        shots = sample_shots(pool if not fewshot_from_self else rows, k, r["id"], rng) if k else []
        prefix = "".join(f"{q_word}: {s['context']}\n{a_word}: {s['choices'][s['gold']]}\n\n" for s in shots)
        ctx = f"{prefix}{q_word}: {r['context']}\n{a_word}:"
        out.append((r["id"], r["gold"], [(ctx, " " + c) for c in r["choices"]], {}))
    return out


def mc_hellaswag(rows, k):
    rng = random.Random(SEED)
    out = []
    for r in rows:
        shots = sample_shots(rows, k, r["id"], rng) if k else []
        prefix = "".join(f"{s['context']} {s['choices'][s['gold']]}\n\n" for s in shots)
        out.append((r["id"], r["gold"], [(prefix + r["context"], " " + c) for c in r["choices"]], {}))
    return out


def fmt_letter_q(r, with_passage=False, q_word="Soru", a_word="Cevap"):
    s = ""
    if with_passage:
        s += f"Metin: {r['passage']}\n"
    s += f"{q_word}: {r['context']}\n"
    for L, c in zip(LETTERS, r["choices"]):
        s += f"{L}. {c}\n"
    return s + f"{a_word}:"


def mc_letters(rows, pool, k, with_passage=False, by_subject=False, q_word="Soru", a_word="Cevap", header=""):
    """MMLU / Belebele style: score ' A' .. ' E' after the listed options."""
    rng = random.Random(SEED)
    out = []
    for r in rows:
        p = [x for x in pool if x.get("subject") == r.get("subject")] if by_subject else pool
        shots = sample_shots(p, k, r["id"], rng) if k else []
        prefix = header + "".join(fmt_letter_q(s, with_passage, q_word, a_word) + f" {LETTERS[s['gold']]}\n\n"
                                  for s in shots)
        ctx = prefix + fmt_letter_q(r, with_passage, q_word, a_word)
        out.append((r["id"], r["gold"], [(ctx, f" {LETTERS[i]}") for i in range(len(r["choices"]))],
                    {"subject": r.get("subject")}))
    return out


def mc_xcopa(rows, pool, k):
    """lm-eval-harness xcopa_tr connectors: cause -> 'çünkü', effect -> 'bu yüzden'."""
    conn = {"cause": "çünkü", "effect": "bu yüzden"}
    rng = random.Random(SEED)

    def ctx_of(r):
        return r["premise"].strip().rstrip(".") + " " + conn[r["question"]]

    def cont(c):
        return " " + c[0].lower() + c[1:]

    out = []
    for r in rows:
        shots = sample_shots(pool, k, r["id"], rng) if k else []
        prefix = "".join(ctx_of(s) + cont(s["choices"][s["gold"]]) + "\n\n" for s in shots)
        out.append((r["id"], r["gold"], [(prefix + ctx_of(r), cont(c)) for c in r["choices"]], {}))
    return out


def mc_xnli(rows):
    """lm-eval-harness xnli_tr: whole sentence 'premise, doğru? Evet|Ayrıca|Hayır, hypothesis' scored from BOS."""
    words = ["Evet", "Ayrıca", "Hayır"]  # entailment, neutral, contradiction
    out = []
    for r in rows:
        conts = [f"{r['premise']}, doğru? {w}, {r['hypothesis']}" for w in words]
        out.append((r["id"], r["gold"], [("", c) for c in conts], {}))
    return out


def mc_winogrande(rows):
    """Partial scoring (harness): context = sentence up to '_' with the option filled in; score the rest."""
    out = []
    for r in rows:
        i = r["sentence"].index("_")
        tail = r["sentence"][i + 1:].strip()
        ctxs = [r["sentence"][:i] + o for o in r["options"]]
        # same continuation for both options; contexts differ
        out.append((r["id"], r["gold"], [(c, " " + tail) for c in ctxs], {}))
    return out


MC_TASKS = {
    # name: (builder, description)
    "arc_tr_25shot": lambda: mc_qa(load("arc_tr"), None, 25, "Soru", "Cevap", True),
    "arc_tr_0shot": lambda: mc_qa(load("arc_tr"), None, 0, "Soru", "Cevap", True),
    "arc_en_25shot": lambda: mc_qa(load("arc_en"), None, 25, "Question", "Answer", True),
    "hellaswag_tr_10shot": lambda: mc_hellaswag(load("hellaswag_tr"), 10),
    "hellaswag_tr_0shot": lambda: mc_hellaswag(load("hellaswag_tr"), 0),
    "piqa_tr_0shot": lambda: mc_qa(load("piqa_tr"), None, 0, "Soru", "Cevap", False),
    "turkish_mmlu_5shot": lambda: mc_letters(load("turkish_mmlu"), load("turkish_mmlu.fewshot"), 5, by_subject=True),
    "turkish_mmlu_0shot": lambda: mc_letters(load("turkish_mmlu"), [], 0),
    "belebele_tr_5shot": lambda: mc_letters(load("belebele_tr"), load("belebele_tr"), 5, with_passage=True),
    "belebele_en_5shot": lambda: mc_letters(load("belebele_en"), load("belebele_en"), 5, with_passage=True,
                                            q_word="Question", a_word="Answer"),
    "xcopa_tr_0shot": lambda: mc_xcopa(load("xcopa_tr"), [], 0),
    "xnli_tr_0shot": lambda: mc_xnli(load("xnli_tr")),
    "winogrande_tr_0shot": lambda: mc_winogrande(load("winogrande_tr")),
    "mmlu_tr_5shot": lambda: mc_letters(load("mmlu_tr"), load("mmlu_tr.fewshot"), 5, by_subject=True),
    "truthfulqa_tr_mc1_0shot": lambda: mc_qa(load("truthfulqa_tr"), None, 0, "Soru", "Cevap", True),
    "bbh_tr_3shot": lambda: mc_bbh(load("bbh_tr"), 3),
}


def mc_bbh(rows, k):
    """BIG-Bench Hard (Turkish), answer-only: 3 exemplars from the same task, score ' (X)' letters."""
    rng = random.Random(SEED)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out = []
    for r in rows:
        shots = sample_shots(by_task[r["task"]], k, r["id"], rng)
        prefix = "".join(f"{s['context']}\nCevap: {s['letters'][s['gold']]}\n\n" for s in shots)
        ctx = f"{prefix}{r['context']}\nCevap:"
        out.append((r["id"], r["gold"], [(ctx, " " + L) for L in r["letters"]], {"subject": r["task"]}))
    return out
# fix the PIQA builder: few-shot pool is the train split
MC_TASKS["piqa_tr_5shot"] = lambda: _piqa5()


def _piqa5():
    rows, pool = load("piqa_tr"), load("piqa_tr.fewshot")
    rng = random.Random(SEED)
    out = []
    for r in rows:
        shots = rng.sample(pool, 5)
        prefix = "".join(f"Soru: {s['context']}\nCevap: {s['choices'][s['gold']]}\n\n" for s in shots)
        out.append((r["id"], r["gold"], [(f"{prefix}Soru: {r['context']}\nCevap:", " " + c) for c in r["choices"]], {}))
    return out


GEN_TASKS = {
    "gsm8k_tr_5shot": ("gsm8k_tr", "Soru", "Cevap"),
    "gsm8k_en_5shot": ("gsm8k_en", "Question", "Answer"),
    "tiny_math_tr_3shot": ("tiny_math_tr", "Soru", "Çözüm"),
}

ALL_TASKS = list(MC_TASKS) + list(GEN_TASKS) + ["bpc_tr", "samples"]


def run_samples(llm, out_dir):
    """Qualitative completions: greedy and the sampling setting from the Bilge model card."""
    from vllm import SamplingParams
    items = json.loads((DATA / "samples_tr.json").read_text(encoding="utf-8"))
    settings = {"greedy": SamplingParams(temperature=0.0, max_tokens=160, seed=SEED),
                "card_sampling": SamplingParams(temperature=0.6, top_p=0.9, repetition_penalty=1.1,
                                                max_tokens=160, seed=SEED)}
    rows = []
    for sname, sp in settings.items():
        outs = llm.generate([it["prompt"] for it in items], sp, use_tqdm=False)
        for it, o in zip(items, outs):
            rows.append({"id": it["id"], "setting": sname, "prompt": it["prompt"], "output": o.outputs[0].text,
                         "tokens": len(o.outputs[0].token_ids)})
    (out_dir / "samples.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return {"task": "samples", "n": len(rows)}


# ------------------------------------------------------------------ scoring core
class Scorer:
    def __init__(self, llm, tok, batch=512):
        self.llm, self.tok, self.batch = llm, tok, batch
        from vllm import SamplingParams
        self.sp = SamplingParams(max_tokens=1, prompt_logprobs=1, temperature=0.0, detokenize=False)
        self.bos = tok.bos_token_id
        # does the tokenizer add a BOS on its own?
        self.adds_bos = bool(tok("a")["input_ids"]) and tok("a")["input_ids"][0] == self.bos and self.bos is not None
        self.n_tokens = 0

    def enc(self, s):
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def pair(self, ctx, cont):
        # move trailing whitespace from context to continuation (harness behaviour)
        n = len(ctx) - len(ctx.rstrip())
        if n:
            cont = ctx[-n:] + cont
            ctx = ctx[:-n]
        whole = self.enc(ctx + cont)
        c_enc = self.enc(ctx) if ctx else []
        cont_enc = whole[len(c_enc):]
        if whole[:len(c_enc)] != c_enc:  # boundary merge: fall back to separate encoding
            cont_enc = self.enc(cont)
            whole = c_enc + cont_enc
        prefix = [self.bos] if self.bos is not None else []
        if not prefix and not c_enc:
            # no BOS token and empty context: condition on the first continuation token
            return whole, 1
        return prefix + whole, len(prefix) + len(whole) - len(cont_enc)

    def logprobs(self, pairs):
        """Return (sum logprob, n tokens, is_greedy) for each (ctx, cont)."""
        from vllm.inputs import TokensPrompt
        reqs = [self.pair(c, x) for c, x in pairs]
        res = []
        for i in range(0, len(reqs), self.batch):
            chunk = reqs[i:i + self.batch]
            outs = self.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in chunk], self.sp,
                                     use_tqdm=False)
            for (ids, start), o in zip(chunk, outs):
                lp, greedy = 0.0, True
                for pos in range(start, len(ids)):
                    d = o.prompt_logprobs[pos]
                    t = ids[pos]
                    lp += d[t].logprob
                    if d[t].rank != 1:
                        greedy = False
                res.append((lp, len(ids) - start, greedy))
                self.n_tokens += len(ids)
        return res


def run_mc(scorer, name, out_dir):
    reqs = MC_TASKS[name]()
    flat = [p for _, _, pairs, _ in reqs for p in pairs]
    t0 = time.time()
    lps = scorer.logprobs(flat)
    dt = time.time() - t0
    k = 0
    acc = accn = 0
    by_subj = {}
    with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
        for doc_id, gold, pairs, meta in reqs:
            scores = lps[k:k + len(pairs)]
            k += len(pairs)
            ll = [s[0] for s in scores]
            lln = [s[0] / max(1, len(p[1])) for s, p in zip(scores, pairs)]
            pred, predn = int(max(range(len(ll)), key=ll.__getitem__)), int(max(range(len(lln)), key=lln.__getitem__))
            acc += pred == gold
            accn += predn == gold
            if meta.get("subject"):
                b = by_subj.setdefault(meta["subject"], [0, 0])
                b[0] += pred == gold
                b[1] += 1
            f.write(json.dumps({"id": doc_id, "gold": gold, "pred": pred, "pred_norm": predn,
                                "ll": [round(x, 4) for x in ll]}, ensure_ascii=False) + "\n")
    n = len(reqs)
    res = {"task": name, "n": n, "acc": acc / n, "acc_norm": accn / n,
           "acc_stderr": math.sqrt(acc / n * (1 - acc / n) / (n - 1)),
           "acc_norm_stderr": math.sqrt(accn / n * (1 - accn / n) / (n - 1)),
           "n_requests": len(flat), "seconds": dt}
    if by_subj:
        res["by_subject"] = {s: a / b for s, (a, b) in by_subj.items()}
    return res


NUM_RE = re.compile(r"-?\d[\d.,]*")


def extract_num(text):
    m = re.search(r"####\s*(-?[\d.,]+)", text)
    s = m.group(1) if m else (NUM_RE.findall(text) or [""])[-1]
    s = s.rstrip(".").replace(",", "")
    # Turkish thousands separator '.' (e.g. 1.200) -> treat 'd.ddd' as integer when followed by 3 digits only
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return s


def run_gsm(llm, tok, name, out_dir):
    from vllm import SamplingParams
    base, qw, aw = GEN_TASKS[name]
    rng = random.Random(SEED)
    if (DATA / f"{base}.fewshot.jsonl").exists():
        rows, pool = load(base), load(base + ".fewshot")
        shots = rng.sample(pool, 5)  # one fixed exemplar set for every question and every model
        prefix = "".join(f"{qw}: {s['question']}\n{aw}: {s['answer']}\n\n" for s in shots)
    else:  # no train split: hold out 3 fixed exemplars, evaluate on the rest
        allr = load(base)
        shots = rng.sample(allr, 3)
        held = {s["id"] for s in shots}
        rows = [r for r in allr if r["id"] not in held]
        prefix = "".join(f"{qw}: {s['question']}\n{aw}: {s['answer']}\n#### {extract_num('#### ' + str(s['gold']))}\n\n"
                         for s in shots)
    prompts = [f"{prefix}{qw}: {r['question']}\n{aw}:" for r in rows]
    stop = [f"\n\n{qw}:", f"{qw}:", "\n\n\n", "<|im_end|>", "<end_of_turn>", "<|endoftext|>"]
    sp = SamplingParams(temperature=0.0, max_tokens=512, stop=stop, seed=SEED)
    t0 = time.time()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    dt = time.time() - t0
    correct, gen_tokens = 0, 0
    with open(out_dir / f"{name}.preds.jsonl", "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            text = o.outputs[0].text
            gen_tokens += len(o.outputs[0].token_ids)
            pred = extract_num(text)
            gold = extract_num("#### " + str(r["gold"]))
            ok = pred == gold
            if not ok:
                try:
                    ok = abs(float(pred) - float(gold)) <= 1e-4 * max(1.0, abs(float(gold)))
                except ValueError:
                    pass
            correct += ok
            f.write(json.dumps({"id": r["id"], "gold": gold, "pred": pred, "ok": ok, "output": text},
                               ensure_ascii=False) + "\n")
    n = len(rows)
    return {"task": name, "n": n, "exact_match": correct / n,
            "exact_match_stderr": math.sqrt(correct / n * (1 - correct / n) / (n - 1)),
            "gen_tokens": gen_tokens, "seconds": dt}


def run_bpc(scorer, out_dir):
    """Tokenizer-independent Turkish language-modelling quality: bits per character / byte
    over the 488 unique Belebele (FLORES) Turkish passages and, if present, FLORES+ devtest sentences."""
    texts = sorted({r["passage"] for r in load("belebele_tr")})
    res = {}
    sets = {"belebele_passages_tr": texts}
    if (DATA / "flores_en_tr.jsonl").exists():
        sets["flores_devtest_tr"] = [r["tr"] for r in load("flores_en_tr")]
        sets["flores_devtest_en"] = [r["en"] for r in load("flores_en_tr")]
    for name, ts in sets.items():
        lps = scorer.logprobs([("", t) for t in ts])
        nll = -sum(x[0] for x in lps)
        chars = sum(len(t) for t in ts)
        byts = sum(len(t.encode("utf-8")) for t in ts)
        toks = sum(x[1] for x in lps)
        words = sum(len(t.split()) for t in ts)
        res[name] = {"n_texts": len(ts), "bits_per_char": nll / math.log(2) / chars,
                     "bits_per_byte": nll / math.log(2) / byts, "nll_per_token": nll / toks,
                     "tokens": toks, "chars": chars, "words": words,
                     "tokens_per_word": toks / words, "chars_per_token": chars / toks}
    return {"task": "bpc_tr", **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = ALL_TASKS if args.tasks == "all" else args.tasks.split(",")
    cfg = AutoConfig.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    kw = {}
    if getattr(cfg, "vision_config", None) is not None:
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    t0 = time.time()
    llm = LLM(model=args.model, revision=args.revision, dtype="bfloat16", seed=SEED,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=True, trust_remote_code=True, **kw)
    load_s = time.time() - t0
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    scorer = Scorer(llm, tok)
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({"model": args.model, "revision": args.revision, "dtype": "bfloat16",
                    "max_model_len": args.max_model_len, "load_seconds": load_s,
                    "tokenizer_adds_bos": scorer.adds_bos, "bos_token": tok.bos_token})
    summary.setdefault("results", {})
    for t in tasks:
        if t in summary["results"] and os.environ.get("EVAL_RESUME") == "1":
            print(f"[eval] skip (done) {t}", flush=True)
            continue
        print(f"[eval] {args.model} :: {t}", flush=True)
        t1 = time.time()
        if t in MC_TASKS:
            r = run_mc(scorer, t, out)
        elif t in GEN_TASKS:
            r = run_gsm(llm, tok, t, out)
        elif t == "bpc_tr":
            r = run_bpc(scorer, out)
        elif t == "samples":
            r = run_samples(llm, out)
        else:
            raise SystemExit(f"unknown task {t}")
        r["wall_seconds"] = time.time() - t1
        summary["results"][t] = r
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in r.items() if k != "by_subject"}, ensure_ascii=False), flush=True)
    print("[eval] done", flush=True)


if __name__ == "__main__":
    main()
