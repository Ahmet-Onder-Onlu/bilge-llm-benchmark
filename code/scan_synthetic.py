"""Count documents that mention an LLM or LLM vendor in BILGEM's synthetic corpora.

Scanned shards (JSON lines with a "text" field), expected under data/<dataset>/:
  BILGE-Synthetic-Math/train-00006-of-00018_generated.json
  BILGE-Synthetic-Stories/train-00006-of-00043_generated.json
  BILGE-Synthetic-Web/data11.json
A match is a mention, not proof of which model generated the text ("Claude" is mostly a person's name).
usage: python code/scan_synthetic.py > scan.txt
"""
import collections
import glob
import json
import re

PATS = {k: re.compile(v, re.I) for k, v in {
    "DeepSeek": r"deep\s?seek", "OpenAI": r"open\s?ai", "ChatGPT": r"chat\s?gpt", "GPT-3/4/5": r"\bgpt-?[345]",
    "Gemma": r"\bgemma\b", "Gemini": r"\bgemini\b", "DeepMind": r"deepmind", "Qwen": r"\bqwen", "Alibaba": r"alibaba",
    "Claude/Anthropic": r"\bclaude\b|anthropic", "Llama/Meta AI": r"\bllama\b|meta ai", "Mistral": r"\bmistral\b",
    "Ben bir yapay zeka": r"\bben (bir )?(yapay zek[aâ]|dil modeli)", "As an AI": r"as an ai|i am an ai|language model",
    "tarafından eğitil": r"tarafından (eğitil|geliştiril)\w* (bir )?(yapay|dil|model|asistan)"}.items()}

for f in sorted(glob.glob("data/BILGE-Synthetic-*/*.json")):
    n, cnt = 0, collections.Counter()
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().rstrip(",")
            if not line or line in "[]":
                continue
            text = json.loads(line)["text"]
            n += 1
            for k, p in PATS.items():
                cnt[k] += bool(p.search(text))
    print("=====", f, "belge:", n)
    for k in PATS:
        print(f"  {k:22s} {cnt[k]:6d}  ({100 * cnt[k] / max(n, 1):.3f}%)")
