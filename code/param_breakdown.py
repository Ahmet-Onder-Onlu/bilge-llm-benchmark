"""Architecture + parameter breakdown from config.json and safetensors headers (no weights loaded).
Usage: python param_breakdown.py out.json <hf id> [<hf id> ...]   (HF cache must already hold the files)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors import safe_open

KEYS = ["architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act", "hidden_activation",
        "max_position_embeddings", "rope_theta", "rope_scaling", "rms_norm_eps", "vocab_size",
        "tie_word_embeddings", "sliding_window", "layer_types", "attention_bias", "qk_norm", "torch_dtype",
        "dtype", "bos_token_id", "eos_token_id", "pad_token_id", "query_pre_attn_scalar",
        "attn_logit_softcapping", "final_logit_softcapping", "use_sliding_window", "max_window_layers",
        "full_attention_interval", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim", "partial_rotary_factor", "attention_dropout",
        "initializer_range", "transformers_version"]


def category(name):
    n = name.lower()
    if "visual" in n or "vision" in n or "mm_projector" in n or "multi_modal" in n:
        return "vision"
    if "embed_tokens" in n or "wte" in n or "word_embeddings" in n:
        return "embedding"
    if "lm_head" in n:
        return "lm_head"
    if re.search(r"(q_proj|k_proj|v_proj|o_proj|qkv|query|key|value|self_attn|attention\.dense|in_proj|out_proj|conv1d|a_log|dt_bias|linear_attn)", n):
        if "norm" in n and "q_norm" not in n and "k_norm" not in n:
            return "norm"
        return "attention"
    if re.search(r"(mlp|gate_proj|up_proj|down_proj|ffn|experts|router)", n):
        return "mlp"
    if "norm" in n or "ln_" in n:
        return "norm"
    return "other"


def main():
    out, ids = sys.argv[1], sys.argv[2:]
    res = {}
    for mid in ids:
        try:
            d = Path(snapshot_download(mid, allow_patterns=["*.json", "*.safetensors"], local_files_only=True))
        except Exception as e:
            print(mid, "not cached:", repr(e)[:150])
            continue
        cfg = json.loads((d / "config.json").read_text())
        text_cfg = cfg.get("text_config", cfg)
        info = {"config": {k: text_cfg.get(k, cfg.get(k)) for k in KEYS if k in text_cfg or k in cfg},
                "raw_config": cfg}
        cats, dtypes, per_layer = defaultdict(int), defaultdict(int), defaultdict(int)
        shapes = {}
        for f in sorted(d.glob("*.safetensors")):
            with safe_open(str(f), "pt") as st:
                for k in st.keys():
                    sl = st.get_slice(k)
                    shp = sl.get_shape()
                    n = 1
                    for s in shp:
                        n *= s
                    cats[category(k)] += n
                    dtypes[sl.get_dtype()] += n
                    m = re.search(r"layers\.(\d+)\.", k)
                    if m:
                        per_layer[int(m.group(1))] += n
                    if m and int(m.group(1)) == 0 or not m:
                        shapes[k] = shp
        total = sum(cats.values())
        info.update({"total_params": total, "by_category": dict(cats), "dtype_params": dict(dtypes),
                     "params_per_layer": {str(k): v for k, v in sorted(per_layer.items())},
                     "layer0_and_global_shapes": shapes})
        tc = info["config"]
        L, H = tc.get("num_hidden_layers"), tc.get("hidden_size")
        kvh = tc.get("num_key_value_heads") or tc.get("num_attention_heads")
        hd = tc.get("head_dim") or (H // tc["num_attention_heads"] if H and tc.get("num_attention_heads") else None)
        lt = tc.get("layer_types")
        n_full = sum(1 for x in lt if x in ("full_attention", "attention")) if isinstance(lt, list) else L
        if L and kvh and hd:
            info["kv_bytes_per_token_bf16_full_layers"] = 2 * 2 * n_full * kvh * hd
            info["kv_note"] = f"{n_full} of {L} layers keep a full KV cache" if n_full != L else "all layers full attention"
        info["non_embedding_params"] = total - cats.get("embedding", 0) - cats.get("lm_head", 0) - cats.get("vision", 0)
        res[mid] = info
        print(mid, f"{total/1e9:.3f}B", {k: f"{v/1e9:.3f}B" for k, v in cats.items()}, flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
