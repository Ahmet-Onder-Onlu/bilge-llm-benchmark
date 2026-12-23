"""Collect every results/<tag>/{lm,speed,mt,emb}/summary.json into CSV + LaTeX tables + PDF figures.
Also runs paired significance tests (McNemar, exact) of Bilge vs every competitor on each MC/GSM task,
using the per-item prediction files.

Usage (local): python code/analyze.py [--gpu-hour-usd 2.0]
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, FIG, TAB = ROOT / "results", ROOT / "paper" / "figures", ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# fixed entity -> colour (reference categorical palette, light mode); Bilge is always slot 1
LM_MODELS = [  # tag, display, hf id, colour, marker
    ("bilge9b", "Bilge-9B-base", "BILGEM-AI/Bilge-9B-base", "#257de0", "o"),
    ("qwen35_9b_base", "Qwen3.5-9B-Base", "Qwen/Qwen3.5-9B-Base", "#f47230", "s"),
    ("qwen3_8b_base", "Qwen3-8B-Base", "Qwen/Qwen3-8B-Base", "#00b894", "D"),
    ("gemma2_9b", "Gemma-2-9B", "google/gemma-2-9b", "#f2a600", "^"),
    ("turkish_gemma_9b", "Turkish-Gemma-9B", "ytu-ce-cosmos/Turkish-Gemma-9b-v0.1", "#ee7fac", "v"),
    ("mergen_qwen35_9b", "Mergen-TR-Qwen3.5-9B", "dogukanvzr/Mergen-TR-Qwen3.5-9B", "#008a17", "P"),
]
# architecture/tokenizer use every model; accuracy/speed only models with a complete evaluation
LM_MODELS_ALL = LM_MODELS
LM_MODELS = [m for m in LM_MODELS_ALL if m[0] != "qwen35_9b_base"]
MT_MODELS = [
    ("bilge27_translate", "Bilge-gemma3-27b-translate", "#257de0"),
    ("gemma3_27b_it", "Gemma-3-27B-it", "#f47230"),
]
EMB_MODELS = [
    ("bilge_emb_1b", "Bilge-embedding-1B", "#257de0"),
    ("qwen3_emb_06b", "Qwen3-Embedding-0.6B", "#f47230"),
    ("qwen3_emb_4b", "Qwen3-Embedding-4B", "#00b894"),
    ("embeddinggemma_300m", "EmbeddingGemma-300M", "#f2a600"),
    ("turkish_e5_large", "Turkish-E5-Large", "#ee7fac"),
    ("me5_large", "mE5-Large", "#008a17"),
]
# task -> (display, metric). Primary metric follows lm-eval-harness conventions.
LM_TASKS = [
    ("arc_tr_25shot", "ARC-C-TR (25)", "acc_norm"),
    ("hellaswag_tr_10shot", "HellaSwag-TR (10)", "acc_norm"),
    ("piqa_tr_0shot", "PIQA-TR (0)", "acc_norm"),
    ("gsm8k_tr_5shot", "GSM8K-TR (5)", "exact_match"),
    ("turkish_mmlu_5shot", "TurkishMMLU (5)", "acc"),
    ("belebele_tr_5shot", "Belebele-TR (5)", "acc"),
    ("xcopa_tr_0shot", "XCOPA-TR (0)", "acc"),
    ("xnli_tr_0shot", "XNLI-TR (0)", "acc"),
    ("winogrande_tr_0shot", "Winogrande-TR (0)", "acc"),
    ("mmlu_tr_5shot", "MMLU-TR (5)", "acc"),
    ("bbh_tr_3shot", "BBH-TR (3)", "acc"),
    ("tiny_math_tr_3shot", "TinyMath-TR (3)", "exact_match"),
    ("truthfulqa_tr_mc1_0shot", "TruthfulQA-TR (0)", "acc"),
]
BILGEM_SET = ["arc_tr_25shot", "gsm8k_tr_5shot", "hellaswag_tr_10shot", "piqa_tr_0shot"]
INDEP_SET = ["turkish_mmlu_5shot", "belebele_tr_5shot", "xcopa_tr_0shot", "xnli_tr_0shot", "winogrande_tr_0shot",
             "mmlu_tr_5shot", "bbh_tr_3shot", "truthfulqa_tr_mc1_0shot"]
MMLU_MATH = ["abstract_algebra", "college_mathematics", "elementary_mathematics", "high_school_mathematics",
             "high_school_statistics"]
MMLU_LOGIC = ["formal_logic", "logical_fallacies"]
BBH_LOGIC = ["logical_deduction", "tracking_shuffled_objects", "penguins_in_a_table", "date_understanding",
             "temporal_sequences", "reasoning_about_colored_objects", "geometric_shapes"]
BBH_LANG = ["hyperbaton", "disambiguation_qa", "snarks", "ruin_names", "salient_translation_error_detection",
            "movie_recommendation"]
EXTRA_TASKS = [("arc_tr_0shot", "acc_norm"), ("hellaswag_tr_0shot", "acc_norm"), ("piqa_tr_5shot", "acc_norm"),
               ("turkish_mmlu_0shot", "acc"), ("arc_en_25shot", "acc_norm"), ("gsm8k_en_5shot", "exact_match"),
               ("belebele_en_5shot", "acc")]
BILGEM_REPORTED = {  # from the Bilge-9B-base model card (no shots/harness disclosed)
    "bilge9b": {"arc_tr_25shot": 54.35, "gsm8k_tr_5shot": 51.48, "hellaswag_tr_10shot": 58.40, "piqa_tr_0shot": 72.91},
    "gemma2_9b": {"arc_tr_25shot": 57.00, "gsm8k_tr_5shot": 51.02, "hellaswag_tr_10shot": 58.04, "piqa_tr_0shot": 69.59},
    "qwen3_8b_base": {"arc_tr_25shot": 52.90, "gsm8k_tr_5shot": 66.34, "hellaswag_tr_10shot": 50.51, "piqa_tr_0shot": 64.04},
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#888888", "axes.labelcolor": "#191919",
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def jload(p):
    return json.loads(p.read_text()) if p.exists() else None


def metric(summ, task, m):
    try:
        return 100 * summ["results"][task][m]
    except (KeyError, TypeError):
        return None


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def write_tex(df, path, fmt="{:.1f}", bold_max_cols=(), bold_min_cols=()):
    cols = list(df.columns)
    lines = []
    best = {c: df[c].max() for c in bold_max_cols if c in df}
    best.update({c: df[c].min() for c in bold_min_cols if c in df})
    for idx, row in df.iterrows():
        cells = [tex_escape(idx)]
        for c in cols:
            v = row[c]
            if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                s = fmt.format(v) if isinstance(v, float) else str(v)
                if c in best and v == best[c]:
                    s = r"\textbf{" + s + "}"
            elif v is None or (isinstance(v, float) and math.isnan(v)):
                s = "--"
            else:
                s = tex_escape(v)
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ significance
def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def correct_vector(tag, task, m):
    p = RES / tag / "lm" / f"{task}.preds.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    if m == "exact_match":
        return {r["id"]: bool(r["ok"]) for r in rows}
    key = "pred_norm" if m == "acc_norm" else "pred"
    return {r["id"]: r[key] == r["gold"] for r in rows}


def bootstrap_ci(vec, n_boot=2000, seed=0):
    import random
    rng = random.Random(seed)
    xs = list(vec.values())
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return 100 * means[int(0.025 * n_boot)], 100 * means[int(0.975 * n_boot)]


# ------------------------------------------------------------------------- LM
def lm_tables():
    rows, extra, bpc = {}, {}, {}
    for tag, disp, hf, col, mk in LM_MODELS:
        s = jload(RES / tag / "lm" / "summary.json")
        if not s:
            continue
        rows[disp] = {d: metric(s, t, m) for t, d, m in LM_TASKS}
        extra[disp] = {t: metric(s, t, m) for t, m in EXTRA_TASKS}
        b = s["results"].get("bpc_tr", {})
        bpc[disp] = {k: b.get(k, {}).get("bits_per_char") for k in ("belebele_passages_tr", "flores_devtest_tr", "flores_devtest_en")}
        bpc[disp].update({"tok_per_word_tr": b.get("belebele_passages_tr", {}).get("tokens_per_word")})
    if not rows:
        return None
    df = pd.DataFrame(rows).T
    disp_of = {t: d for t, d, _ in LM_TASKS}
    # averages only over tasks every model has finished, so all models are averaged over the same set
    def common(ts):
        return [disp_of[t] for t in ts if df[disp_of[t]].notna().all()]
    sets = {"BİLGEM ort.": common(BILGEM_SET), "Bağımsız ort.": common(INDEP_SET),
            "Genel ort.": common([t for t, _, _ in LM_TASKS])}
    for k, cols in sets.items():
        df[k] = df[cols].mean(axis=1) if cols else float("nan")
    (RES / "lm_avg_sets.json").write_text(json.dumps(sets, ensure_ascii=False, indent=1))
    df.to_csv(RES / "lm_main.csv")
    write_tex(df[[disp_of[t] for t in BILGEM_SET] + ["BİLGEM ort."]], TAB / "lm_bilgem.tex",
              bold_max_cols=list(df.columns))
    write_tex(df[[disp_of[t] for t in INDEP_SET] + ["Bağımsız ort.", "Genel ort."]], TAB / "lm_indep.tex",
              bold_max_cols=list(df.columns))
    # capability groups (macro averages; sub-scores from per-subject results)
    def sub(s, task, subjects):
        bs = (s or {}).get("results", {}).get(task, {}).get("by_subject", {})
        v = [bs[x] for x in subjects if x in bs]
        return 100 * sum(v) / len(v) if v else None

    caps = {}
    for tag, disp, *_ in LM_MODELS:
        s = jload(RES / tag / "lm" / "summary.json")
        if not s or disp not in df.index:
            continue
        row = df.loc[disp]
        parts = {
            "GSM8K-TR": row[disp_of["gsm8k_tr_5shot"]], "TinyMath-TR": row[disp_of["tiny_math_tr_3shot"]],
            "MMLU-TR mat.": sub(s, "mmlu_tr_5shot", MMLU_MATH), "TurkishMMLU mat.": sub(s, "turkish_mmlu_5shot", ["Mathematics"]),
            "BBH-TR mantık": sub(s, "bbh_tr_3shot", BBH_LOGIC), "BBH-TR dil": sub(s, "bbh_tr_3shot", BBH_LANG),
            "MMLU-TR mantık": sub(s, "mmlu_tr_5shot", MMLU_LOGIC),
        }
        def avg(keys):
            v = [x for x in keys if x is not None and not (isinstance(x, float) and math.isnan(x))]
            return sum(v) / len(v) if v and len(v) == len(keys) else None  # only when every component exists
        caps[disp] = {
            **parts,
            "Matematik": avg([parts["GSM8K-TR"], parts["TinyMath-TR"], parts["MMLU-TR mat."], parts["TurkishMMLU mat."]]),
            "Mantık/Akıl yürütme": avg([parts["BBH-TR mantık"], parts["MMLU-TR mantık"], row[disp_of["xcopa_tr_0shot"]],
                                        row[disp_of["winogrande_tr_0shot"]], row[disp_of["xnli_tr_0shot"]], row[disp_of["arc_tr_25shot"]]]),
            "Türkçe bilgi": avg([row[disp_of["turkish_mmlu_5shot"]], row[disp_of["mmlu_tr_5shot"]], row[disp_of["truthfulqa_tr_mc1_0shot"]]]),
            "Türkçe anlama": avg([row[disp_of["belebele_tr_5shot"]], row[disp_of["hellaswag_tr_10shot"]],
                                  row[disp_of["piqa_tr_0shot"]], parts["BBH-TR dil"]]),
        }
    cp = pd.DataFrame(caps).T
    cp.to_csv(RES / "lm_capabilities.csv")
    write_tex(cp[["Matematik", "Mantık/Akıl yürütme", "Türkçe bilgi", "Türkçe anlama"]], TAB / "lm_caps.tex",
              bold_max_cols=list(cp.columns))
    write_tex(cp[["GSM8K-TR", "TinyMath-TR", "MMLU-TR mat.", "TurkishMMLU mat.", "BBH-TR mantık", "MMLU-TR mantık", "BBH-TR dil"]],
              TAB / "lm_caps_detail.tex", bold_max_cols=list(cp.columns))
    # per-task BBH and MMLU-TR subject tables
    for task, fname in (("bbh_tr_3shot", "bbh_by_task"), ("mmlu_tr_5shot", "mmlu_tr_by_subject"), ("turkish_mmlu_5shot", "tmmlu_by_subject")):
        d = {}
        for tag, disp, *_ in LM_MODELS:
            s = jload(RES / tag / "lm" / "summary.json")
            bs = (s or {}).get("results", {}).get(task, {}).get("by_subject")
            if bs:
                d[disp] = {k: 100 * v for k, v in bs.items()}
        if d:
            t = pd.DataFrame(d)
            t.to_csv(RES / f"{fname}.csv")
            if fname != "mmlu_tr_by_subject":
                write_tex(t, TAB / f"{fname}.tex")
    ex = pd.DataFrame(extra).T
    ex.to_csv(RES / "lm_extra.csv")
    # TR vs EN gap
    gap = pd.DataFrame({
        "ARC TR": df[disp_of["arc_tr_25shot"]], "ARC EN": ex["arc_en_25shot"],
        "GSM8K TR": df[disp_of["gsm8k_tr_5shot"]], "GSM8K EN": ex["gsm8k_en_5shot"],
        "Belebele TR": df[disp_of["belebele_tr_5shot"]], "Belebele EN": ex["belebele_en_5shot"]})
    gap["Ort. TR-EN"] = ((gap["ARC TR"] - gap["ARC EN"]) + (gap["GSM8K TR"] - gap["GSM8K EN"]) +
                         (gap["Belebele TR"] - gap["Belebele EN"])) / 3
    gap.to_csv(RES / "lm_tr_en_gap.csv")
    write_tex(gap, TAB / "lm_gap.tex")
    # shot sensitivity
    sens = pd.DataFrame({
        "ARC 0": ex["arc_tr_0shot"], "ARC 25": df[disp_of["arc_tr_25shot"]],
        "HS 0": ex["hellaswag_tr_0shot"], "HS 10": df[disp_of["hellaswag_tr_10shot"]],
        "PIQA 0": df[disp_of["piqa_tr_0shot"]], "PIQA 5": ex["piqa_tr_5shot"],
        "TMMLU 0": ex["turkish_mmlu_0shot"], "TMMLU 5": df[disp_of["turkish_mmlu_5shot"]]})
    sens.to_csv(RES / "lm_shots.csv")
    write_tex(sens, TAB / "lm_shots.tex")
    bp = pd.DataFrame(bpc).T.dropna(axis=1, how="all")
    bp.to_csv(RES / "lm_bpc.csv")
    write_tex(bp, TAB / "lm_bpc.tex", fmt="{:.3f}", bold_min_cols=["belebele_passages_tr", "flores_devtest_tr", "flores_devtest_en"])
    # reproduction table vs Bilge card
    rep = []
    name = {t: d for t, d, *_ in LM_MODELS}
    for tag, rv in BILGEM_REPORTED.items():
        if name[tag] not in df.index:
            continue
        for t in BILGEM_SET:
            ours = df.loc[name[tag], disp_of[t]]
            rep.append({"model": name[tag], "task": disp_of[t], "reported": rv[t], "ours": ours, "diff": ours - rv[t]})
    if rep:
        rp = pd.DataFrame(rep)
        rp.to_csv(RES / "lm_reproduction.csv", index=False)
        (TAB / "lm_repro.tex").write_text("\n".join(
            f"{tex_escape(r.model)} & {tex_escape(r.task)} & {r.reported:.2f} & " + ("-- & --" if pd.isna(r.ours) else f"{r.ours:.2f} & {r.diff:+.2f}") + " \\\\"
            for r in rp.itertuples()) + "\n")
    # significance: Bilge vs each competitor
    sig = []
    for t, d, m in LM_TASKS:
        base = correct_vector("bilge9b", t, m)
        if base is None:
            continue
        lo, hi = bootstrap_ci(base)
        sig.append({"task": d, "vs": "Bilge-9B-base (95% CI)", "bilge": 100 * sum(base.values()) / len(base),
                    "other": None, "b": None, "c": None, "p": None, "ci_lo": lo, "ci_hi": hi})
        for tag, disp, *_ in LM_MODELS[1:]:
            other = correct_vector(tag, t, m)
            if other is None:
                continue
            ids = base.keys() & other.keys()
            b = sum(1 for i in ids if base[i] and not other[i])
            c = sum(1 for i in ids if other[i] and not base[i])
            sig.append({"task": d, "vs": disp, "bilge": 100 * sum(base[i] for i in ids) / len(ids),
                        "other": 100 * sum(other[i] for i in ids) / len(ids), "b": b, "c": c,
                        "p": mcnemar_exact(b, c)})
    if sig:
        sg = pd.DataFrame(sig)
        sg.to_csv(RES / "lm_significance.csv", index=False)
        piv = sg[sg["p"].notna()].pivot(index="task", columns="vs", values="p")
        diff = sg[sg["p"].notna()].assign(d=lambda x: x.bilge - x.other).pivot(index="task", columns="vs", values="d")
        lines = []
        order = [d for _, d, _ in LM_TASKS if d in piv.index]
        for task in order:
            cells = [tex_escape(task)]
            for tag, disp, *_ in LM_MODELS[1:]:
                if disp not in piv.columns or pd.isna(piv.loc[task, disp]):
                    cells.append("--")
                    continue
                p, dd = piv.loc[task, disp], diff.loc[task, disp]
                star = "$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""
                cells.append(f"{dd:+.1f}{star}")
            lines.append(" & ".join(cells) + r" \\")
        (TAB / "lm_sig.tex").write_text("\n".join(lines) + "\n")
    return df, ex, bp


def fig_lm(df):
    tasks = [d for _, d, _ in LM_TASKS]
    models = [m for m in LM_MODELS if m[1] in df.index]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.8 / len(models)
    for i, (tag, disp, hf, col, mk) in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * w for j in range(len(tasks))]
        ax.bar(xs, [df.loc[disp, t] for t in tasks], width=w * 0.92, color=col, label=disp, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(tasks, fontsize=6.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 100)
    ax.legend(ncol=len(models), fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.tight_layout()
    fig.savefig(FIG / "lm_bars.pdf")
    plt.close(fig)


def fig_bpc(bp):
    models = [m for m in LM_MODELS if m[1] in bp.index and pd.notna(bp.loc[m[1], "belebele_passages_tr"])]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    vals = [bp.loc[m[1], "belebele_passages_tr"] for m in models]
    ax.barh([m[1] for m in models], vals, color=[m[3] for m in models], height=0.6)
    for y, v in enumerate(vals):
        ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=7, color="#191919")
    ax.invert_yaxis()
    ax.set_xlabel("Karakter başına bit (Türkçe, düşük = iyi)")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "bpc.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------- tokenizers
def tokenizer_tables():
    t = {}
    for p in sorted(RES.glob("*/tokenizer.json")):
        t.update(jload(p) or {})
    if not t:
        return None
    rows = {}
    alias = {m[2]: m[1] for m in LM_MODELS_ALL}
    alias.update({"BILGEM-AI/Bilge-gemma3-27b-translate": "Bilge-gemma3-27b-translate",
                  "BILGEM-AI/Bilge-embedding-1B": "Bilge-embedding-1B",
                  "tiktoken:cl100k_base": "cl100k_base (GPT-4)", "google/gemma-3-27b-it": "Gemma-3-27B-it", "tiktoken:o200k_base": "o200k_base (GPT-4o)"})
    for k, v in t.items():
        c = v["corpora"]
        rows[alias.get(k, k)] = {
            "Sözlük": v["vocab_size"],
            "TR tok/kelime (Belebele)": c.get("belebele_tr", {}).get("tokens_per_word"),
            "EN tok/kelime (Belebele)": c.get("belebele_en", {}).get("tokens_per_word"),
            "TR tok/kelime (FLORES)": c.get("flores_tr", {}).get("tokens_per_word"),
            "TR/EN oranı": (c["belebele_tr"]["tokens"] / c["belebele_en"]["tokens"]) if "belebele_tr" in c and "belebele_en" in c else None,
            "Türkçe-karakterli token %": 100 * v["vocab_with_turkish_chars_frac"] if "vocab_with_turkish_chars_frac" in v else None,
        }
    df = pd.DataFrame(rows).T.sort_values("TR tok/kelime (Belebele)").dropna(axis=1, how="all")
    df["Sözlük"] = df["Sözlük"].map(lambda v: f"{int(v):,}".replace(",", "."))
    df.to_csv(RES / "tokenizers.csv")
    write_tex(df, TAB / "tokenizers.tex", fmt="{:.2f}", bold_min_cols=["TR tok/kelime (Belebele)", "TR tok/kelime (FLORES)", "TR/EN oranı"])
    # segmentation examples for Bilge vs others
    ex_words = ["Çekoslovakyalılaştıramadıklarımızdanmışsınız", "gidebileceklerdi", "İstanbul'dakilerin",
                "öğretmenlerimizden", "değerlendirilebilecek"]
    lines = []
    for k in ["BILGEM-AI/Bilge-9B-base", "Qwen/Qwen3.5-9B-Base", "google/gemma-2-9b", "tiktoken:cl100k_base"]:
        if k not in t:
            continue
        for w in ex_words[:3]:
            seg = t[k]["examples"].get(w, [])
            lines.append(f"{tex_escape(alias.get(k, k))} & {len(seg)} & \\texttt{{{tex_escape('|'.join(s.strip() for s in seg))}}} \\\\")
    (TAB / "tok_examples.tex").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    d = df["TR tok/kelime (Belebele)"].dropna()
    cols = ["#257de0" if "Bilge" in n else "#9c9c9c" for n in d.index]
    ax.barh(d.index, d.values, color=cols, height=0.6)
    for y, v in enumerate(d.values):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=7, color="#191919")
    ax.invert_yaxis()
    ax.set_xlabel("TR kelime başına token (düşük = iyi)", fontsize=7.5)
    ax.set_xlim(0, d.max() * 1.18)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "fertility.pdf")
    plt.close(fig)
    return df


def arch_table():
    """Cross-model architecture/parameter table read from each model's own config + safetensors headers."""
    lines = []
    for tag, disp, *_ in LM_MODELS_ALL + [(a, b) for a, b, _ in MT_MODELS]:
        a = jload(RES / tag / "arch.json")
        if not a:
            continue
        if "config" not in a:
            a = next(iter(a.values()))
        c, cat = a["config"], a["by_category"]
        B = lambda x: f"{x / 1e9:.2f}"
        emb = cat.get("embedding", 0) + cat.get("lm_head", 0)
        vocab = next((v[0] for k, v in a.get("layer0_and_global_shapes", {}).items() if k.endswith("embed_tokens.weight")), None)
        tied = "hayır" if "lm_head" in cat else "evet"
        lines.append(" & ".join([tex_escape(disp), B(a["total_params"]), B(cat.get("vision", 0)) if cat.get("vision") else "0",
                                 B(emb), B(cat.get("attention", 0)), B(cat.get("mlp", 0)), str(c["num_hidden_layers"]),
                                 str(c["hidden_size"]), str(c["intermediate_size"]),
                                 f'{c["num_attention_heads"]}/{c["num_key_value_heads"]}', str(c["head_dim"]),
                                 f"{vocab:,}".replace(",", ".") if vocab else "--", tied,
                                 f'{a["kv_bytes_per_token_bf16_full_layers"] / 1024:.0f}']) + r" \\")
    if lines:
        (TAB / "arch_compare.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- speed
def speed_tables(gpu_hour_usd, lm_df):
    rows, curves = [], {}
    for tag, disp, hf, col, mk in LM_MODELS + [(a, b, None, c, "o") for a, b, c in MT_MODELS]:
        s = jload(RES / tag / "speed" / "summary.json")
        if not s:
            continue
        curves[disp] = (col, mk, s["levels"])
        best = max(s["levels"], key=lambda x: x["output_tok_per_s"])
        one = next((x for x in s["levels"] if x["concurrency"] == 1), s["levels"][0])
        hour_cost = gpu_hour_usd
        rows.append({
            "model": disp, "startup_s": s["startup_s"],
            "c1 TTFT ms": 1000 * one["ttft_mean"], "c1 TPOT ms": 1000 * one["tpot_mean"],
            "c1 tok/s": one["output_tok_per_s"], "c1 kelime/s": one["output_words_per_s"],
            "max tok/s": best["output_tok_per_s"], "max kelime/s": best["output_words_per_s"],
            "max @c": best["concurrency"],
            "$/1M çıkış token": hour_cost / (best["output_tok_per_s"] * 3600) * 1e6,
            "$/1M TR kelime": hour_cost / (best["output_words_per_s"] * 3600) * 1e6,
            "Wh/1k kelime": best["joule_per_output_word"] * 1000 / 3600 if best["joule_per_output_word"] else None,
            "W ort.": best["gpu_power_w_mean"],
            "giriş tok (ort.)": one["prompt_tokens_mean"], "giriş kelime (ort.)": one["prompt_words_mean"],
            "çıkış kelime/256 tok": one["output_words_mean"],
        })
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(RES / "speed.csv")
    write_tex(df[["c1 TTFT ms", "c1 TPOT ms", "c1 kelime/s", "max tok/s", "max kelime/s", "$/1M çıkış token",
                  "$/1M TR kelime", "Wh/1k kelime"]], TAB / "speed.tex", fmt="{:.2f}",
              bold_max_cols=["c1 kelime/s", "max tok/s", "max kelime/s"],
              bold_min_cols=["c1 TTFT ms", "c1 TPOT ms", "$/1M çıkış token", "$/1M TR kelime", "Wh/1k kelime"])
    # throughput curves (two panels, one axis each)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for disp, (col, mk, lv) in curves.items():
        cs = [x["concurrency"] for x in lv]
        axs[0].plot(cs, [x["output_tok_per_s"] for x in lv], color=col, marker=mk, ms=4, lw=1.5, label=disp)
        axs[1].plot(cs, [x["output_words_per_s"] for x in lv], color=col, marker=mk, ms=4, lw=1.5, label=disp)
    for a, yl in zip(axs, ["Çıkış token/s", "Çıkış Türkçe kelime/s"]):
        a.set_xscale("log", base=2)
        a.set_xlabel("Eşzamanlı istek")
        a.set_ylabel(yl)
    axs[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "throughput.pdf")
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
    for disp, (col, mk, lv) in curves.items():
        cs = [x["concurrency"] for x in lv]
        axs[0].plot(cs, [1000 * x["ttft_p50"] for x in lv], color=col, marker=mk, ms=4, lw=1.5, label=disp)
        axs[1].plot(cs, [1000 * x["tpot_p50"] for x in lv], color=col, marker=mk, ms=4, lw=1.5, label=disp)
    for a, yl in zip(axs, ["TTFT medyan (ms)", "TPOT medyan (ms)"]):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("Eşzamanlı istek")
        a.set_ylabel(yl)
    axs[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "latency.pdf")
    plt.close(fig)
    # accuracy vs cost (LM track)
    if lm_df is not None:
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for tag, disp, hf, col, mk in LM_MODELS:
            if disp in df.index and disp in lm_df.index:
                x, y = df.loc[disp, "$/1M TR kelime"], lm_df.loc[disp, "Genel ort."]
                ax.scatter([x], [y], color=col, marker=mk, s=36, edgecolor="white", linewidth=1, zorder=3)
                ax.annotate(disp, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6, color="#191919")
        ax.set_xlabel(f"$ / 1M üretilen Türkçe kelime (A100 @ ${gpu_hour_usd:.2f}/saat)")
        ax.set_ylabel("Genel ortalama doğruluk (%)")
        fig.tight_layout()
        fig.savefig(FIG / "acc_vs_cost.pdf")
        plt.close(fig)
    return df


# ------------------------------------------------------------------------- MT/emb
def mt_tables():
    rows = {}
    for tag, disp, col in MT_MODELS:
        s = jload(RES / tag / "mt" / "summary.json")
        if not s:
            continue
        r = s["results"]
        rows[disp] = {
            "WMT18 EN→TR BLEU": r.get("wmt18_en2tr", {}).get("bleu"),
            "WMT18 EN→TR chrF++": r.get("wmt18_en2tr", {}).get("chrf++"),
            "WMT18 EN→TR COMET": 100 * r["wmt18_en2tr"]["comet22"] if "comet22" in r.get("wmt18_en2tr", {}) else None,
            "WMT18 TR→EN BLEU": r.get("wmt18_tr2en", {}).get("bleu"),
            "WMT18 TR→EN COMET": 100 * r["wmt18_tr2en"]["comet22"] if "comet22" in r.get("wmt18_tr2en", {}) else None,
            "FLORES EN→TR BLEU": r.get("flores_en2tr", {}).get("bleu"),
            "FLORES EN→TR chrF++": r.get("flores_en2tr", {}).get("chrf++"),
            "FLORES EN→TR COMET": 100 * r["flores_en2tr"]["comet22"] if "comet22" in r.get("flores_en2tr", {}) else None,
            "FLORES TR→EN BLEU": r.get("flores_tr2en", {}).get("bleu"),
            "FLORES TR→EN COMET": 100 * r["flores_tr2en"]["comet22"] if "comet22" in r.get("flores_tr2en", {}) else None,
            "EA-MT chrF++": r.get("eamt_en2tr", {}).get("chrf++_multiref"),
            "EA-MT COMET": 100 * r["eamt_en2tr"]["comet22"] if "comet22" in r.get("eamt_en2tr", {}) else None,
            "EA-MT M-ETA": r.get("eamt_en2tr", {}).get("m_eta"),
        }
    if not rows:
        return None
    df = pd.DataFrame(rows).T.dropna(axis=1, how="all")
    df.to_csv(RES / "mt.csv")
    write_tex(df, TAB / "mt.tex", fmt="{:.1f}", bold_max_cols=list(df.columns))
    return df


def emb_tables():
    rows = {}
    for tag, disp, col in EMB_MODELS:
        s = jload(RES / tag / "emb" / "summary.json")
        if not s:
            continue
        rows[disp] = {"Param (M)": s["params"] / 1e6, "Boyut": s["dim"], "STSb-TR ρ": s["stsb_tr_spearman"],
                      "Belebele nDCG@10": s["belebele_retrieval"]["ndcg@10"],
                      "Belebele R@1": s["belebele_retrieval"]["r@1"], "XNLI-TR AP": s["xnli_tr_pair_ap"],
                      "cümle/s": s["short_sent_per_s"]}
    if not rows:
        return None
    df = pd.DataFrame(rows).T
    df.to_csv(RES / "emb.csv")
    write_tex(df, TAB / "emb.tex", bold_max_cols=["STSb-TR ρ", "Belebele nDCG@10", "Belebele R@1", "XNLI-TR AP", "cümle/s"])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-hour-usd", type=float, default=2.0)
    args = ap.parse_args()
    out = lm_tables()
    lm_df = None
    if out:
        lm_df, ex, bp = out
        fig_lm(lm_df)
        fig_bpc(bp)
        print(lm_df.round(2).to_string())
    tk = tokenizer_tables()
    if tk is not None:
        print(tk.round(2).to_string())
    arch_table()
    sp = speed_tables(args.gpu_hour_usd, lm_df)
    if sp is not None:
        print(sp.round(2).to_string())
    for f in (mt_tables, emb_tables):
        d = f()
        if d is not None:
            print(d.round(2).to_string())


if __name__ == "__main__":
    main()
