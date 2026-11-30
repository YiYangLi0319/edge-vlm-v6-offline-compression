#!/usr/bin/env python3
"""De-quantize REAL GGUF mmproj files via gguf.dequantize and measure exact val_cos / val_rel_l2
against frozen BF16 visual tower!"""
import copy, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import gguf

def load_gguf_into_vis(base_vis, gguf_path: Path):
    vis = copy.deepcopy(base_vis)
    r = gguf.GGUFReader(str(gguf_path))
    sd = vis.state_dict()
    mapped = 0
    for t in r.tensors:
        name = t.name
        if name == "v.position_embd.weight":
            continue
        hf_k = None
        if name.startswith("v.blk."):
            parts = name.split(".")
            bi = parts[2]
            rest = ".".join(parts[3:])
            m = {
                "attn_qkv.weight": f"blocks.{bi}.attn.qkv.weight",
                "attn_qkv.bias":   f"blocks.{bi}.attn.qkv.bias",
                "attn_out.weight": f"blocks.{bi}.attn.proj.weight",
                "attn_out.bias":   f"blocks.{bi}.attn.proj.bias",
                "ffn_up.weight":   f"blocks.{bi}.mlp.linear_fc1.weight",
                "ffn_up.bias":     f"blocks.{bi}.mlp.linear_fc1.bias",
                "ffn_down.weight": f"blocks.{bi}.mlp.linear_fc2.weight",
                "ffn_down.bias":   f"blocks.{bi}.mlp.linear_fc2.bias",
                "ln1.weight":      f"blocks.{bi}.norm1.weight",
                "ln1.bias":        f"blocks.{bi}.norm1.bias",
                "ln2.weight":      f"blocks.{bi}.norm2.weight",
                "ln2.bias":        f"blocks.{bi}.norm2.bias",
            }
            hf_k = m.get(rest)
        elif name == "mm.0.weight": hf_k = "merger.linear_fc1.weight"
        elif name == "mm.0.bias":   hf_k = "merger.linear_fc1.bias"
        elif name == "mm.2.weight": hf_k = "merger.linear_fc2.weight"
        elif name == "mm.2.bias":   hf_k = "merger.linear_fc2.bias"
        elif name == "v.post_ln.weight": hf_k = "merger.norm.weight"
        elif name == "v.post_ln.bias":   hf_k = "merger.norm.bias"
        if hf_k and hf_k in sd:
            arr = gguf.quants.dequantize(t.data, t.tensor_type)
            ten = torch.from_numpy(np.array(arr, copy=True)).to(sd[hf_k].dtype)
            if ten.shape != sd[hf_k].shape:
                ten = ten.reshape(sd[hf_k].shape)
            sd[hf_k] = ten
            mapped += 1
    vis.load_state_dict(sd)
    return vis, mapped

def get_vis_out(vis, pv, grid):
    out = vis(pv, grid_thw=grid)
    if isinstance(out, torch.Tensor): return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None: return out.pooler_output
    if hasattr(out, "last_hidden_state"): return out.last_hidden_state
    return out[0]

def main():
    base = "models/compact36864-rank-v1"
    rows = [json.loads(l) for l in open("/tmp/v5_work/mmproj_train/train1600_640.jsonl") if l.strip()]
    rng = random.Random(42)
    idx = list(range(len(rows))); rng.shuffle(idx)
    val_rows = [rows[i] for i in idx[:32]]

    proc = AutoProcessor.from_pretrained(base)
    full = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16)
    teacher = full.model.visual.to("cuda:0").eval()

    batches = []
    with torch.no_grad():
        for i in range(0, len(val_rows), 8):
            imgs = [Image.open(r["image640"]).convert("RGB") for r in val_rows[i:i+8]]
            inp = proc.image_processor(images=imgs, return_tensors="pt")
            for im in imgs: im.close()
            pv = inp["pixel_values"].to("cuda:0", dtype=torch.bfloat16)
            grid = inp["image_grid_thw"].to("cuda:0")
            tgt = get_vis_out(teacher, pv, grid).float().detach()
            batches.append((pv, grid, tgt))

    def eval_vis(vis):
        vis = vis.to("cuda:0").eval()
        cs, rs = [], []
        with torch.no_grad():
            for pv, grid, tgt in batches:
                pred = get_vis_out(vis, pv, grid).float()
                cs.append(F.cosine_similarity(pred, tgt, dim=-1).mean().item())
                rs.append(((pred - tgt).norm() / tgt.norm()).item())
        vis.cpu()
        return sum(cs)/len(cs), sum(rs)/len(rs)

    base_cpu = full.model.visual.cpu()
    targets = [
        ("v40_mmproj_ref (Q4_K)", Path("/tmp/v40_mmproj_orig.gguf")),
        ("bw_distill_q3k (REAL GGUF)", Path("/tmp/v5_work/distill_qat/bw_distill_q3k/mmproj-q.gguf")),
        ("bw_distill_mix8 (REAL GGUF)", Path("/tmp/v5_work/distill_qat/bw_distill_mix8/mmproj-q.gguf")),
        ("bw_distill_q3k_mmq4k (REAL)", Path("/tmp/v5_work/distill_qat/bw_distill_q3k_mmq4k/mmproj-q.gguf")),
        ("distill_q3k_slow (REAL GGUF)", Path("/tmp/v5_work/distill_qat/distill_q3k_slow/mmproj-q.gguf")),
        ("qat_q3k (REAL GGUF)", Path("/tmp/v5_work/mmproj_train/qat_q3k/mmproj-q3k.gguf")),
        ("qat_mix8 (REAL GGUF)", Path("/tmp/v5_work/mmproj_train/qat_mix8/mmproj-mix8.gguf")),
        ("ft_full_q4k (REAL GGUF)", Path("/tmp/v5_work/mmproj_train/ft_full/mmproj-q4k.gguf")),
    ]
    for label, p in targets:
        if not p.exists():
            print(f"  MISSING {label}: {p}")
            continue
        vis, m = load_gguf_into_vis(base_cpu, p)
        c, r = eval_vis(vis)
        print(f"  {label:32s} size={p.stat().st_size/1e6:6.2f}MB mapped={m:3d} REAL_cos={c:.6f} REAL_rel_l2={r:.4f}", flush=True)

if __name__ == "__main__":
    main()
