"""Weight-provenance probe: is Bilge-9B derived from another open checkpoint?

For every pair (A, B) of local model directories, compares per-layer weights:
  * direct cosine of same-shaped attention matrices (q/k/v/o) for every layer pair (max over B's layers,
    so depth up-scaling or layer dropping is also caught);
  * permutation-robust row matching: for sampled rows of A's q_proj / gate_proj / up_proj, the highest |cos|
    against all rows of B's matrix in the best-matching layer (catches reordered heads / FFN neurons and
    width-expanded FFNs);
  * Pearson correlation of RMSNorm weight vectors (input / post-attention / q_norm / k_norm);
  * cosine of input-embedding and LM-head rows for tokens whose surface string exists in both vocabularies
    (catches tokenizer transplantation onto an old checkpoint).
Independent models give ~0 on all direct tests and ~0.06-0.08 on max-row matching (random baseline);
a fine-tuned / continued-pretrained derivative gives values close to 1.

usage: python weight_probe.py out.json name=dir name=dir ...
"""
import json
import math
import sys
from pathlib import Path

import torch
from safetensors import safe_open

torch.set_grad_enabled(False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
G = torch.Generator().manual_seed(1234)


class Ckpt:
    def __init__(self, d):
        self.d = Path(d)
        self.cfg = json.loads((self.d / "config.json").read_text())
        self.cfg = self.cfg.get("text_config", self.cfg)
        self.idx = {}
        for f in sorted(self.d.glob("*.safetensors")):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    self.idx[k] = f
        self.L = self.cfg["num_hidden_layers"]
        pre = [k for k in self.idx if ".layers.0.self_attn.q_proj.weight" in k][0]
        self.prefix = pre.split("layers.0.")[0]

    def get(self, name):
        f = self.idx[name]
        with safe_open(f, "pt") as h:
            return h.get_tensor(name).to(DEV, torch.float32)

    def layer(self, i, part):
        return self.get(f"{self.prefix}layers.{i}.{part}.weight")

    def has(self, i, part):
        return f"{self.prefix}layers.{i}.{part}.weight" in self.idx

    def tensor_by_suffix(self, suf):
        ks = [k for k in self.idx if k.endswith(suf)]
        return self.get(ks[0]) if ks else None


def cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def pearson(a, b):
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def max_row_cos(A, B, n=512):
    """for n random rows of A, best |cos| against all rows of B; returns mean of those maxima"""
    if A.shape[1] != B.shape[1]:
        return None
    idx = torch.randperm(A.shape[0], generator=G)[:n].to(DEV)
    a = torch.nn.functional.normalize(A[idx], dim=1)
    b = torch.nn.functional.normalize(B, dim=1)
    return float((a @ b.T).abs().max(dim=1).values.mean())


def random_baseline(dim, m, n=512):
    a = torch.nn.functional.normalize(torch.randn(n, dim, generator=G), dim=1)
    b = torch.nn.functional.normalize(torch.randn(m, dim, generator=G), dim=1)
    return float((a @ b.T).abs().max(dim=1).values.mean())


def vocab(d):
    t = json.loads((Path(d) / "tokenizer.json").read_text())
    return t["model"]["vocab"]


def compare(A, B, nameA, nameB):
    out = {"pair": f"{nameA} vs {nameB}", "layers": [A.L, B.L]}
    attn = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
    # direct cosine, best layer match
    for p in attn:
        best = []
        Bw = [B.layer(j, p) for j in range(B.L)]
        for i in range(A.L):
            a = A.layer(i, p)
            vals = [abs(cos(a, b)) for b in Bw if b.shape == a.shape]
            best.append(max(vals) if vals else None)
        del Bw
        v = [x for x in best if x is not None]
        out[f"direct_cos_{p.split('.')[-1]}"] = {"mean_best": sum(v) / len(v) if v else None,
                                                 "max": max(v) if v else None, "per_layer": best}
    # permutation-robust row matching on a few aligned depths (relative position)
    rows = {}
    for p in ["self_attn.q_proj", "mlp.gate_proj", "mlp.up_proj"]:
        vals = []
        for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
            i = min(A.L - 1, round(frac * (A.L - 1)))
            a = A.layer(i, p)
            js = range(B.L)
            best = 0.0
            for j in js:
                r = max_row_cos(a, B.layer(j, p), n=256)
                if r is not None:
                    best = max(best, r)
            vals.append(best)
        b0 = B.layer(0, p)
        rows[p.split(".")[-1]] = {"mean": sum(vals) / len(vals), "per_depth": vals,
                                   "random_baseline": random_baseline(b0.shape[1], b0.shape[0])}
    out["max_row_cos"] = rows
    # norm vectors
    norms = {}
    for p in ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]:
        if not (A.has(0, p) and B.has(0, p)):
            continue
        vals = []
        for i in range(A.L):
            j = min(B.L - 1, round(i * (B.L - 1) / max(1, A.L - 1)))
            a, b = A.layer(i, p), B.layer(j, p)
            if a.shape == b.shape:
                vals.append(pearson(a, b))
        if vals:
            norms[p] = {"mean_pearson": sum(vals) / len(vals), "max": max(vals)}
    out["norm_pearson"] = norms
    # shared-token embedding rows
    try:
        va, vb = vocab(A.d), vocab(B.d)
        shared = [t for t in va if t in vb]
        emb = {}
        for suf in ["embed_tokens.weight", "lm_head.weight"]:
            Ea, Eb = A.tensor_by_suffix(suf), B.tensor_by_suffix(suf)
            if Ea is None or Eb is None or Ea.shape[1] != Eb.shape[1]:
                continue
            ia = torch.tensor([va[t] for t in shared if va[t] < Ea.shape[0] and vb[t] < Eb.shape[0]], device=DEV)
            ib = torch.tensor([vb[t] for t in shared if va[t] < Ea.shape[0] and vb[t] < Eb.shape[0]], device=DEV)
            c = torch.nn.functional.cosine_similarity(Ea[ia], Eb[ib], dim=1)
            emb[suf] = {"n_shared": int(len(ia)), "mean_cos": float(c.mean()), "frac_cos_gt_0.5": float((c > 0.5).float().mean())}
        out["shared_token_embeddings"] = emb
    except Exception as ex:
        out["shared_token_embeddings"] = {"error": repr(ex)[:200]}
    return out


def main():
    outp = sys.argv[1]
    models = dict(a.split("=", 1) for a in sys.argv[2:])
    ck = {k: Ckpt(v) for k, v in models.items()}
    for k, c in ck.items():
        print(k, c.L, "layers", c.cfg.get("hidden_size"), c.cfg.get("intermediate_size"), flush=True)
    names = list(ck)
    res = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = compare(ck[names[i]], ck[names[j]], names[i], names[j])
            short = {k: (v if not isinstance(v, dict) else
                         {kk: (vv if not isinstance(vv, dict) else {x: y for x, y in vv.items() if x != "per_layer"})
                          for kk, vv in v.items() if kk != "per_layer"}) for k, v in r.items()}
            print(json.dumps(short, ensure_ascii=False), flush=True)
            res.append(r)
            torch.cuda.empty_cache()
    Path(outp).write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
