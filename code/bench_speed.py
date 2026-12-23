"""Serving speed / energy benchmark on one A100 80GB, BF16, identical Turkish workload for every model.

Starts `vllm serve` (prefix caching OFF so repeated prompts cannot be served from cache), logs nvidia-smi
every 0.5 s, and drives /v1/completions with streaming at several concurrency levels.
Every request: a Turkish Belebele passage + question as prompt, exactly OUT_TOKENS generated tokens
(ignore_eos + min_tokens), so token-level work is equal; words-per-second shows the tokenizer effect.

Usage: python bench_speed.py --model <id> --out results/<tag>/speed [--chat]
"""
import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

DATA = Path(os.environ.get("BENCH_DATA", Path(__file__).resolve().parent.parent / "data"))
PORT = int(os.environ.get("BENCH_PORT", "8011"))
URL = f"http://127.0.0.1:{PORT}"


def prompts(n, seed):
    rows = [json.loads(l) for l in open(DATA / "belebele_tr.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        out.append(f"Aşağıdaki metni okuyun ve soruyu ayrıntılı biçimde Türkçe olarak yanıtlayın.\n\n"
                   f"Metin: {r['passage']}\n\nSoru: {r['context']}\n\nYanıt:")
    return out


async def one(session, model, prompt, out_tokens, seed):
    body = {"model": model, "prompt": prompt, "max_tokens": out_tokens, "min_tokens": out_tokens,
            "ignore_eos": True, "temperature": 0.0, "stream": True, "seed": seed,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, times, text, usage = None, [], [], None
    async with session.post(f"{URL}/v1/completions", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                if c.get("text"):
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    times.append(now)
                    text.append(c["text"])
    e2e = time.perf_counter() - t0
    gen = "".join(text)
    n_out = usage["completion_tokens"] if usage else len(times)
    tpot = (e2e - ttft) / max(1, n_out - 1) if ttft is not None else None
    return {"ttft": ttft, "e2e": e2e, "tpot": tpot, "prompt_tokens": usage["prompt_tokens"] if usage else None,
            "completion_tokens": n_out, "out_words": len(gen.split()), "out_chars": len(gen),
            "in_words": len(prompt.split()), "in_chars": len(prompt)}


async def run_level(model, conc, n_req, out_tokens, seed):
    ps = prompts(n_req, seed)
    sem = asyncio.Semaphore(conc)
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        async def task(i, p):
            async with sem:
                return await one(s, model, p, out_tokens, seed + i)
        t0 = time.time()
        res = await asyncio.gather(*[task(i, p) for i, p in enumerate(ps)])
        t1 = time.time()
    return t0, t1, res


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


def summarize(conc, t0, t1, res, smi_rows):
    dur = t1 - t0
    win = [r for r in smi_rows if t0 <= r["t"] <= t1]
    power = sum(r["power"] for r in win) / len(win) if win else None
    energy_j = power * dur if power else None
    out_tok = sum(r["completion_tokens"] for r in res)
    in_tok = sum(r["prompt_tokens"] or 0 for r in res)
    out_words = sum(r["out_words"] for r in res)
    in_words = sum(r["in_words"] for r in res)
    return {
        "concurrency": conc, "requests": len(res), "duration_s": dur,
        "req_per_s": len(res) / dur, "output_tok_per_s": out_tok / dur, "total_tok_per_s": (in_tok + out_tok) / dur,
        "output_words_per_s": out_words / dur, "input_words_per_s": in_words / dur,
        "prompt_tokens_mean": in_tok / len(res), "prompt_words_mean": in_words / len(res),
        "output_tokens_mean": out_tok / len(res), "output_words_mean": out_words / len(res),
        "ttft_mean": sum(r["ttft"] for r in res) / len(res), "ttft_p50": pct([r["ttft"] for r in res], .5),
        "ttft_p99": pct([r["ttft"] for r in res], .99),
        "tpot_mean": sum(r["tpot"] for r in res) / len(res), "tpot_p50": pct([r["tpot"] for r in res], .5),
        "tpot_p99": pct([r["tpot"] for r in res], .99),
        "e2e_mean": sum(r["e2e"] for r in res) / len(res),
        "gpu_power_w_mean": power, "energy_j": energy_j,
        "joule_per_output_token": energy_j / out_tok if energy_j else None,
        "joule_per_output_word": energy_j / out_words if energy_j and out_words else None,
        "gpu_mem_used_mib_max": max((r["mem"] for r in win), default=None),
        "gpu_util_mean": sum(r["util"] for r in win) / len(win) if win else None,
    }


def read_smi(path):
    rows = []
    if not path.exists():
        return rows
    for line in open(path):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5 or p[0].startswith("timestamp"):
            continue
        try:
            t = time.mktime(time.strptime(p[0].split(".")[0], "%Y/%m/%d %H:%M:%S")) + float("0." + p[0].split(".")[1])
            rows.append({"t": t, "power": float(p[1]), "mem": float(p[2]), "util": float(p[3])})
        except (ValueError, IndexError):
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="1,4,16,64,128")
    ap.add_argument("--out-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--extra", default="")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    smi_path = out / "smi.csv"
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,power.draw,memory.used,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader,nounits", "-lms", "500"], stdout=open(smi_path, "w"))
    cmd = ["vllm", "serve", args.model, "--dtype", "bfloat16", "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", "0.90", "--no-enable-prefix-caching", "--port", str(PORT),
           "--served-model-name", "m", "--seed", "0", "--trust-remote-code"] + args.extra.split()
    try:  # text-only benchmark: reserve no memory for vision encoders
        from transformers import AutoConfig
        if getattr(AutoConfig.from_pretrained(args.model, trust_remote_code=True), "vision_config", None) is not None:
            cmd += ["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0})]
    except Exception as e:
        print("[speed] config probe failed:", repr(e)[:200], flush=True)
    print("[speed]", " ".join(cmd), flush=True)
    log = open(out / "server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t_start = time.time()
    try:
        import urllib.request
        while True:
            if srv.poll() is not None:
                raise SystemExit("server died; see server.log")
            try:
                urllib.request.urlopen(f"{URL}/health", timeout=2)
                break
            except Exception:
                time.sleep(3)
        startup = time.time() - t_start
        print(f"[speed] server ready in {startup:.0f}s", flush=True)
        # warm-up (not measured)
        asyncio.run(run_level("m", 8, 16, 32, 999))
        results = []
        for i, conc in enumerate(int(x) for x in args.levels.split(",")):
            n_req = max(16, min(4 * conc, 512))
            t0, t1, res = asyncio.run(run_level("m", conc, n_req, args.out_tokens, 1000 * (i + 1)))
            time.sleep(1.5)
            s = summarize(conc, t0, t1, res, read_smi(smi_path))
            results.append(s)
            with open(out / f"requests_c{conc}.jsonl", "w") as f:
                for r in res:
                    f.write(json.dumps(r) + "\n")
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}), flush=True)
        # idle power for reference
        time.sleep(5)
        idle = [r["power"] for r in read_smi(smi_path) if r["t"] > time.time() - 4]
        (out / "summary.json").write_text(json.dumps({
            "model": args.model, "startup_s": startup, "out_tokens": args.out_tokens,
            "max_model_len": args.max_model_len, "idle_power_w": sum(idle) / len(idle) if idle else None,
            "levels": results}, indent=1))
    finally:
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
        smi.terminate()
    # copy the memory / KV-cache lines from the server log
    kv = [l.strip() for l in open(out / "server.log", errors="ignore")
          if any(k in l for k in ("KV cache", "Model loading took", "model weights", "GPU KV cache size",
                                  "Maximum concurrency", "Available KV cache memory"))]
    (out / "memory_lines.txt").write_text("\n".join(kv))
    print("[speed] done", flush=True)


if __name__ == "__main__":
    main()
