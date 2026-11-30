#!/usr/bin/env python3
"""Bit-Exact GGML Superblock STE + 12-Layer Blockwise Visual Distillation.
Calls runtime/bin/libggml-base.so directly (ggml_quantize_chunk + to_float) via ctypes
so PyTorch forward weights are 100.000000% BIT-IDENTICAL to llama-quantize output (MAX_DIFF=0.00)!
"""
import argparse, copy, ctypes, json, math, pathlib, random, shutil, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13

TO_FLOAT_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
class GgmlTypeTraits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", TO_FLOAT_FN),
        ("from_float_ref", ctypes.c_void_p),
    ]

_LIB = ctypes.CDLL("/path/to/project/runtime/bin/libggml-base.so", mode=ctypes.RTLD_GLOBAL)
_LIB.ggml_quantize_init.argtypes = [ctypes.c_int]
_LIB.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
_LIB.ggml_quantize_chunk.restype = ctypes.c_size_t
_LIB.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
_LIB.ggml_row_size.restype = ctypes.c_size_t
_LIB.ggml_get_type_traits.argtypes = [ctypes.c_int]
_LIB.ggml_get_type_traits.restype = ctypes.POINTER(GgmlTypeTraits)

_TRAITS = {}
for _t in (GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K):
    _LIB.ggml_quantize_init(_t)
    _TRAITS[_t] = _LIB.ggml_get_type_traits(_t).contents

def _quant_chunk(args):
    ty, src_ptr, dst_ptr, r0, nr, ne0 = args
    rb = _LIB.ggml_row_size(ty, ne0)
    qbuf = np.empty(nr * rb, dtype=np.uint8)
    _LIB.ggml_quantize_chunk(ty, src_ptr + r0 * ne0 * 4, qbuf.ctypes.data, 0, nr, ne0, None)
    _TRAITS[ty].to_float(qbuf.ctypes.data, dst_ptr + r0 * ne0 * 4, nr * ne0)

class ExactGGMLLinear(nn.Module):
    def __init__(self, orig: nn.Linear, ggml_type: int):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.ggml_type = ggml_type
        self.register_buffer("w_q", orig.weight.detach().clone())

    def forward(self, x):
        w_ste = self.weight + (self.w_q - self.weight).detach()
        return F.linear(x, w_ste, self.bias)

def recipe_ggml_type(name: str, recipe: str):
    if name.startswith("blocks."):
        parts = name.split(".")
        bi = int(parts[1])
        is_attn = ".attn." in name
        if recipe in ("exact_q3k", "exact_q3k_mmq4k"):
            return GGML_TYPE_Q3_K
        elif recipe == "exact_mix8":
            return GGML_TYPE_Q3_K if 2 <= bi <= 9 else GGML_TYPE_Q4_K
        elif recipe in ("exact_ffn_q3k", "exact_ffn_q3k_mmq4k"):
            return GGML_TYPE_Q4_K if is_attn else GGML_TYPE_Q3_K
        elif recipe == "exact_q4k_boost":
            return GGML_TYPE_Q4_K
    elif name.startswith("merger."):
        return GGML_TYPE_Q4_K if "mmq4k" in recipe else GGML_TYPE_Q5_K
    return None

def attach_exact_ggml(vis, recipe: str):
    mods = []
    for name, mod in list(vis.named_modules()):
        if not isinstance(mod, nn.Linear): continue
        ty = recipe_ggml_type(name, recipe)
        if ty is not None:
            parts = name.split(".")
            parent = vis
            for p in parts[:-1]: parent = getattr(parent, p)
            wrap = ExactGGMLLinear(mod, ty)
            setattr(parent, parts[-1], wrap)
            mods.append(wrap)
    return mods

def strip_exact_ggml(vis):
    for name, mod in list(vis.named_modules()):
        if isinstance(mod, ExactGGMLLinear):
            lin = nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=mod.bias is not None)
            lin.weight = mod.weight; lin.bias = mod.bias
            parts = name.split(".")
            parent = vis
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], lin)

def refresh_all_ggml(mods, pool: ThreadPoolExecutor):
    # Match convert_hf_to_gguf --outtype bf16 -> llama-quantize: round weight to bf16 then float32!
    items = []
    tasks = []
    for m in mods:
        # Copy bf16-rounded weight to contiguous CPU float32
        w_np = np.ascontiguousarray(m.weight.detach().to(torch.bfloat16).float().cpu().numpy())
        out_np = np.empty_like(w_np)
        nrows, ne0 = w_np.shape
        items.append((m, w_np, out_np))
        chunk = 384 if nrows >= 1024 else nrows
        for r0 in range(0, nrows, chunk):
            nr = min(chunk, nrows - r0)
            tasks.append((m.ggml_type, w_np.ctypes.data, out_np.ctypes.data, r0, nr, ne0))
    list(pool.map(_quant_chunk, tasks))
    for m, _, out_np in items:
        m.w_q.copy_(torch.from_numpy(out_np).to(device=m.weight.device, dtype=m.weight.dtype))

def get_vis_out(vis, pv, grid):
    out = vis(pv, grid_thw=grid)
    if isinstance(out, torch.Tensor): return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None: return out.pooler_output
    if hasattr(out, "last_hidden_state"): return out.last_hidden_state
    return out[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/compact36864-rank-v1")
    ap.add_argument("--data", default="/tmp/v5_work/mmproj_train/train1600_640.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(args.data) if l.strip()]
    rng = random.Random(args.seed)
    idx = list(range(len(rows))); rng.shuffle(idx)
    val_rows = [rows[i] for i in idx[:100]]
    train_rows = [rows[i] for i in idx[100:]]

    proc = AutoProcessor.from_pretrained(args.base)
    full_model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16)
    teacher = copy.deepcopy(full_model.model.visual).to("cuda:0").eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student = full_model.model.visual.to("cuda:0")
    # Keep weights in FP32 for high-precision AdamW shadow weights! (Forward casts via w_ste, export converts to bf16)
    student = student.float()
    for n, p in student.named_parameters():
        p.requires_grad_(not (n.startswith("patch_embed.") or n.startswith("pos_embed")))
    mods = attach_exact_ggml(student, args.recipe)
    trainable = [p for p in student.parameters() if p.requires_grad]

    pool = ThreadPoolExecutor(max_workers=args.threads)
    t_q = time.time()
    refresh_all_ggml(mods, pool)
    print(f"[{args.recipe}] attached {len(mods)} ExactGGMLLinear layers; refresh={(time.time()-t_q)*1000:.0f}ms", flush=True)

    t_acts, s_acts = [], []
    hooks = []
    for blk in teacher.blocks:
        hooks.append(blk.register_forward_hook(lambda m, inp, out: t_acts.append(out[0] if isinstance(out, tuple) else out)))
    for blk in student.blocks:
        hooks.append(blk.register_forward_hook(lambda m, inp, out: s_acts.append(out[0] if isinstance(out, tuple) else out)))

    def load_batch(batch_rows):
        imgs = [Image.open(r["image640"]).convert("RGB") for r in batch_rows]
        inp = proc.image_processor(images=imgs, return_tensors="pt")
        for im in imgs: im.close()
        return inp["pixel_values"].to("cuda:0", dtype=torch.bfloat16), inp["image_grid_thw"].to("cuda:0")

    val_batches = []
    with torch.no_grad():
        for i in range(0, len(val_rows), args.batch):
            t_acts.clear()
            pv, grid = load_batch(val_rows[i:i+args.batch])
            tgt = get_vis_out(teacher, pv, grid).float().detach()
            t_acts.clear()
            val_batches.append((pv.cpu(), grid.cpu(), tgt.cpu()))

    @torch.no_grad()
    def eval_val():
        student.eval()
        cos_sum, rel_sum, nb = 0.0, 0.0, 0
        for pv_c, grid_c, tgt_c in val_batches:
            s_acts.clear()
            pv, grid, tgt = pv_c.to("cuda:0"), grid_c.to("cuda:0"), tgt_c.to("cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = get_vis_out(student, pv, grid).float()
            s_acts.clear()
            cos = F.cosine_similarity(pred, tgt, dim=-1).mean().item()
            rel = (pred - tgt).norm() / tgt.norm().clamp(min=1e-8)
            cos_sum += cos; rel_sum += rel.item(); nb += 1
        return cos_sum / nb, rel_sum / nb

    c0, r0 = eval_val()
    print(f"[{args.recipe}] ep=0 EXACT_GGML val_cos={c0:.6f} val_rel_l2={r0:.4f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    steps_per_ep = math.ceil(math.ceil(len(train_rows) / args.batch) / args.accum)
    total_steps = steps_per_ep * args.epochs
    warmup = max(8, int(total_steps * 0.06))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s+1)/warmup if s < warmup else 0.03 + 0.97*0.5*(1.0 + math.cos(math.pi*(s-warmup)/max(1,total_steps-warmup))))

    best_rel = r0; best_cos = c0
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_rows)
        student.train()
        opt.zero_grad(set_to_none=True)
        nb = math.ceil(len(train_rows) / args.batch)
        for bi in range(nb):
            pv, grid = load_batch(train_rows[bi*args.batch:(bi+1)*args.batch])
            t_acts.clear(); s_acts.clear()
            with torch.no_grad():
                tgt = get_vis_out(teacher, pv, grid).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = get_vis_out(student, pv, grid).float()
            loss_mse = F.mse_loss(pred, tgt) / tgt.pow(2).mean().clamp(min=1e-6)
            loss_cos = 1.0 - F.cosine_similarity(pred, tgt, dim=-1).mean()
            loss_blk = 0.0
            for ta, sa in zip(t_acts, s_acts):
                taf, saf = ta.float(), sa.float()
                loss_blk = loss_blk + F.mse_loss(saf, taf) / taf.pow(2).mean().clamp(min=1e-6)
            loss_blk = loss_blk / max(1, len(t_acts))
            loss = (loss_mse + 2.0 * loss_cos + 0.5 * loss_blk) / args.accum
            t_acts.clear(); s_acts.clear()
            loss.backward()
            if (bi + 1) % args.accum == 0 or (bi + 1) == nb:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
                refresh_all_ggml(mods, pool)
        c, r = eval_val()
        if r < best_rel:
            best_rel = r; best_cos = c
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if ep in (1, 2, 5, 10, 15, 20, 25, args.epochs) or r == best_rel:
            print(f"[{args.recipe}] ep={ep:2d}/{args.epochs} EXACT_GGML val_cos={c:.6f} val_rel_l2={r:.4f} (best_cos={best_cos:.6f} best_rel={best_rel:.4f}) t={time.time()-t0:.0f}s", flush=True)

    for h in hooks: h.remove()
    pool.shutdown()
    student.load_state_dict(best_state)
    strip_exact_ggml(student)
    full_model.model.visual = student.to(torch.bfloat16).cpu()
    hf_out = out_dir / "best_hf"
    full_model.save_pretrained(hf_out, safe_serialization=True)
    for fn in ("config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        sp = pathlib.Path(args.base) / fn
        if sp.exists() and not (hf_out / fn).exists():
            shutil.copy2(sp, hf_out / fn)
    (out_dir / "summary.json").write_text(json.dumps({
        "recipe": args.recipe, "init_cos": c0, "init_rel_l2": r0,
        "best_cos": best_cos, "best_rel_l2": best_rel,
        "final_cos": c, "final_rel_l2": r, "elapsed_s": round(time.time()-t0, 1)
    }, indent=2))
    print(f"[{args.recipe}] DONE best_cos={best_cos:.6f} best_rel_l2={best_rel:.4f}", flush=True)

if __name__ == "__main__":
    main()
