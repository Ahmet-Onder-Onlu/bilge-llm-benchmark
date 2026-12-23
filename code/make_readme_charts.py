"""Draw the README charts (assets/*.png) from results/*.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "assets"
OUT.mkdir(exist_ok=True)
BLUE, GREY, INK, MUTED, GRID = "#257de0", "#a9aeb5", "#191919", "#5c6066", "#e6e8eb"
SHORT = {"Bilge-9B-base": "Bilge-9B", "Qwen3-8B-Base": "Qwen3-8B", "Gemma-2-9B": "Gemma-2-9B",
         "Turkish-Gemma-9B": "Turkish-Gemma-9B", "Mergen-TR-Qwen3.5-9B": "Mergen-TR-9B"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "figure.facecolor": "white",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def tr(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def clean(ax, left=False):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def bars(ax, s, title, digits=0, prefix="", ascending=False):
    s = s.sort_values(ascending=not ascending)  # best at the top
    ax.barh(range(len(s)), s.values, height=0.58, color=[BLUE if "Bilge" in i else GREY for i in s.index])
    ax.set_yticks(range(len(s)), s.index)
    for t in ax.get_yticklabels():
        t.set_fontweight("bold" if "Bilge" in t.get_text() else "normal")
    for i, v in enumerate(s.values):
        ax.text(v + s.max() * 0.015, i, prefix + tr(v, digits), va="center", fontsize=9.5)
    ax.set_xlim(0, s.max() * 1.18)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, pad=8)
    clean(ax)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


sp = pd.read_csv(RES / "speed.csv", index_col=0).loc[list(SHORT)].rename(index=SHORT)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.9))
bars(ax[0], sp["max tok/s"], "Çıkış verimi: token/s")
bars(ax[1], sp["max kelime/s"], "Çıkış verimi: Türkçe kelime/s")
fig.text(0.01, -0.04, "Tek A100 80GB, BF16, 128 eşzamanlı istek, istek başına 256 çıkış tokenı.", fontsize=8.5, color=MUTED)
fig.tight_layout(w_pad=3)
save(fig, "hiz.png")

lm = pd.read_csv(RES / "lm_main.csv", index_col=0).rename(index=SHORT)
tasks = [c for c in lm.columns if not c.endswith("ort.")]
order = sorted(tasks, key=lambda t: lm.loc["Bilge-9B", t] - lm.drop("Bilge-9B")[t].mean())
MK = {"Qwen3-8B": "D", "Gemma-2-9B": "^", "Turkish-Gemma-9B": "v", "Mergen-TR-9B": "s"}
fig, ax = plt.subplots(figsize=(9.2, 5.4))
for i, t in enumerate(order):
    ax.plot([lm[t].min(), lm[t].max()], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle="round")
for m, k in MK.items():
    ax.scatter(lm.loc[m, order], range(len(order)), marker=k, s=42, color="#8b9098", edgecolor="white", lw=1, zorder=2, label=m)
ax.scatter(lm.loc["Bilge-9B", order], range(len(order)), s=95, color=BLUE, edgecolor="white", lw=1.5, zorder=3, label="Bilge-9B")
ax.set_yticks(range(len(order)), order)
ax.set_xlim(15, 95)
ax.set_xlabel("Doğruluk (%)   ·   parantez içi: few-shot örnek sayısı")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
clean(ax)
h, l = ax.get_legend_handles_labels()
ax.legend(h[-1:] + h[:-1], l[-1:] + l[:-1], ncol=5, frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), fontsize=9,
          columnspacing=1.2, handletextpad=0.3)
save(fig, "dogruluk.png")

tk = pd.read_csv(RES / "tokenizers.csv", index_col=0)["TR tok/kelime (Belebele)"]
tk = tk.drop(["Bilge-gemma3-27b-translate", "Turkish-Gemma-9B", "Mergen-TR-Qwen3.5-9B"])
tk = tk.rename({"Bilge-9B-base": "Bilge-9B", "Gemma-3-27B-it": "Gemma-3", "Gemma-2-9B": "Gemma-2", "Qwen3.5-9B-Base": "Qwen3.5",
                "Qwen3-8B-Base": "Qwen3", "o200k_base (GPT-4o)": "GPT-4o (o200k)", "cl100k_base (GPT-4)": "GPT-4 (cl100k)"})
bp = pd.read_csv(RES / "lm_bpc.csv", index_col=0)["belebele_passages_tr"].dropna().rename(SHORT)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2))
bars(ax[0], tk, "Türkçe kelime başına token (düşük = iyi)", 2, ascending=True)
bars(ax[1], bp, "Karakter başına bit, BPC (düşük = iyi)", 3, ascending=True)
fig.tight_layout(w_pad=3)
save(fig, "tokenizer_bpc.png")

fig, ax = plt.subplots(figsize=(7.4, 4.1))
OFF = {"Mergen-TR-9B": (0, -15, "center"), "Qwen3-8B": (0, 9, "center")}
for m in SHORT.values():
    x, y, b = sp.loc[m, "$/1M TR kelime"], lm.loc[m, "Genel ort."], m == "Bilge-9B"
    ax.scatter(x, y, s=110 if b else 70, color=BLUE if b else "#8b9098", edgecolor="white", lw=1.5, zorder=3)
    dx, dy, ha = OFF.get(m, (0, 10, "center"))
    ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9.5, fontweight="bold" if b else "normal")
ax.set_xlim(0.1, 0.65)
ax.set_ylim(53, 69)
ax.set_xlabel("1M Türkçe kelime üretme maliyeti (ABD doları; A100 = 2 dolar/saat varsayımı)")
ax.set_ylabel("13 görev ortalaması (%)")
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
clean(ax)
save(fig, "maliyet_dogruluk.png")
