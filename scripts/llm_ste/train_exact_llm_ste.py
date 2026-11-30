#!/usr/bin/env python3
"""Bit-Exact imatrix-weighted libggml-base.so STE BF16-Teacher KL + Factual Caption Distillation
for Qwen3.5-0.8B (30,720 compact vocab, 24 hybrid GDN+Attn layers).
"""
import argparse, copy, ctypes, json, math, pathlib, random, shlex, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import gguf

GGML_MAP = {"Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "IQ4_XS": 23}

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
for _t in GGML_MAP.values():
    _LIB.ggml_quantize_init(_t)
    _TRAITS[_t] = _LIB.ggml_get_type_traits(_t).contents

def _quant_chunk(args):
    ty, src_ptr, dst_ptr, r0, nr, ne0, im_ptr = args
    rb = _LIB.ggml_row_size(ty, ne0)
    qbuf = np.empty(nr * rb, dtype=np.uint8)
    _LIB.ggml_quantize_chunk(ty, src_ptr + r0 * ne0 * 4, qbuf.ctypes.data, 0, nr, ne0, im_ptr)
    _TRAITS[ty].to_float(qbuf.ctypes.data, dst_ptr + r0 * ne0 * 4, nr * ne0)

def build_recipe_map(recipe: str):
    """Parse base v5.0 320-tensor pin map and apply target recipe downgrades."""
    cmd = pathlib.Path("artifacts/v5.0-20261130/model_rebuild_command_v5.0.txt").read_text().strip()
    toks = shlex.split(cmd)
    tt = {}
    i = 0
    while i < len(toks):
        if toks[i] == "--tensor-type":
            pat, ty = toks[i+1].rsplit("=", 1)
            name = pat.lstrip("^").rstrip("$").replace("\\.", ".")
            tt[name] = ty
            i += 2
        else:
            i += 1
    if recipe in ("v6_llm_248_kl", "v6_llm_248_acc"):
        return tt
    # 243.4 MB recipe: + 4 ffn_down, 4 ssm_out (10,14,17,18), 12 attn_k/v, blk.0.attn_qkv -> Q3_K
    for name, ty in list(tt.items()):
        if ty == "Q4_K":
            if "ffn_down" in name:
                tt[name] = "Q3_K"
            elif "ssm_out" in name and any(f"blk.{b}." in name for b in (10, 14, 17, 18)):
                tt[name] = "Q3_K"
            elif ".attn_k." in name or ".attn_v." in name:
                tt[name] = "Q3_K"
            elif name == "blk.0.attn_qkv.weight":
                tt[name] = "Q3_K"
    if recipe == "v6_llm_243_ste":
        return tt
    # 239.0 MB recipe: + 6 more ssm_out (1,2,4,5,9,16) -> Q3_K, 3 attn_q (7,11,15) -> Q3_K, 2 attn_qkv (9,12) -> Q2_K
    for name, ty in list(tt.items()):
        if ty == "Q4_K" and "ssm_out" in name and any(f"blk.{b}." in name for b in (1, 2, 4, 5, 9, 16)):
            tt[name] = "Q3_K"
        elif ty == "Q4_K" and ".attn_q." in name and any(f"blk.{b}." in name for b in (7, 11, 15)):
            tt[name] = "Q3_K"
        elif ty == "Q3_K" and ".attn_qkv." in name and any(f"blk.{b}." in name for b in (9, 12)):
            tt[name] = "Q2_K"
    return tt

def hf_to_gguf_name(hf_name: str):
    # hf_name under language_model, e.g., layers.0.mlp.up_proj
    if not hf_name.startswith("layers."):
        return None
    parts = hf_name.split(".")
    bi = parts[1]
    rest = ".".join(parts[2:])
    m = {
        "mlp.gate_proj": f"blk.{bi}.ffn_gate.weight",
        "mlp.up_proj": f"blk.{bi}.ffn_up.weight",
        "mlp.down_proj": f"blk.{bi}.ffn_down.weight",
        "linear_attn.in_proj_qkv": f"blk.{bi}.attn_qkv.weight",
        "linear_attn.in_proj_z": f"blk.{bi}.attn_gate.weight",
        "linear_attn.out_proj": f"blk.{bi}.ssm_out.weight",
        "self_attn.q_proj": f"blk.{bi}.attn_q.weight",
        "self_attn.k_proj": f"blk.{bi}.attn_k.weight",
        "self_attn.v_proj": f"blk.{bi}.attn_v.weight",
        "self_attn.o_proj": f"blk.{bi}.attn_output.weight",
    }
    return m.get(rest)

class ExactImatrixLinear(nn.Module):
    def __init__(self, orig: nn.Linear, ggml_type: int, im_arr: np.ndarray | None):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.ggml_type = ggml_type
        self.im_arr = im_arr
        self.register_buffer("w_q", orig.weight.detach().clone())

    def forward(self, x):
        w_ste = self.weight + (self.w_q - self.weight).detach()
        return F.linear(x, w_ste.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)

def load_imatrix():
    im_path = "experiment_lab/runs/quality-r4/official-ppl-20261118-v1/ppl-attribution-v1/imatrix-out.gguf"
    r = gguf.GGUFReader(im_path)
    raw = {t.name: np.array(t.data, dtype=np.float32) for t in r.tensors}
    out = {}
    for k, v in raw.items():
        if k.endswith(".in_sum2"):
            base = k[:-len(".in_sum2")]
            cnt = float(raw[base + ".counts"][0])
            out[base] = np.ascontiguousarray(v / max(1.0, cnt), dtype=np.float32)
    return out

def attach_llm_ste(lm, tt_map, im_map):
    mods = []
    for name, mod in list(lm.named_modules()):
        if not isinstance(mod, nn.Linear): continue
        gn = hf_to_gguf_name(name)
        if gn and gn in tt_map and tt_map[gn] in GGML_MAP:
            ty = GGML_MAP[tt_map[gn]]
            im_arr = im_map.get(gn)
            parts = name.split(".")
            parent = lm
            for p in parts[:-1]: parent = getattr(parent, p)
            wrap = ExactImatrixLinear(mod, ty, im_arr)
            setattr(parent, parts[-1], wrap)
            mods.append(wrap)
    return mods

def strip_llm_ste(lm):
    for name, mod in list(lm.named_modules()):
        if isinstance(mod, ExactImatrixLinear):
            lin = nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=mod.bias is not None)
            lin.weight = mod.weight; lin.bias = mod.bias
            parts = name.split(".")
            parent = lm
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], lin)

def refresh_all_llm(mods, pool: ThreadPoolExecutor):
    items, tasks = [], []
    for m in mods:
        w_np = np.ascontiguousarray(m.weight.detach().to(torch.bfloat16).float().cpu().numpy())
        out_np = np.empty_like(w_np)
        nrows, ne0 = w_np.shape
        im_ptr = m.im_arr.ctypes.data if m.im_arr is not None else None
        items.append((m, w_np, out_np))
        chunk = 512 if nrows >= 1024 else nrows
        for r0 in range(0, nrows, chunk):
            tasks.append((m.ggml_type, w_np.ctypes.data, out_np.ctypes.data, r0, min(chunk, nrows - r0), ne0, im_ptr))
    list(pool.map(_quant_chunk, tasks))
    for m, _, out_np in items:
        m.w_q.copy_(torch.from_numpy(out_np).to(device=m.weight.device, dtype=m.weight.dtype))

def quantize_embed_once(embed_weight: torch.Tensor, im_arr: np.ndarray | None, pool: ThreadPoolExecutor):
    """Apply exact Q5_K quantization to frozen token_embd.weight so forward matches GGUF."""
    w_np = np.ascontiguousarray(embed_weight.detach().to(torch.bfloat16).float().cpu().numpy())
    out_np = np.empty_like(w_np)
    nrows, ne0 = w_np.shape
    im_ptr = im_arr.ctypes.data if im_arr is not None else None
    tasks = [(13, w_np.ctypes.data, out_np.ctypes.data, r0, min(1024, nrows - r0), ne0, im_ptr) for r0 in range(0, nrows, 1024)]
    list(pool.map(_quant_chunk, tasks))
    return torch.from_numpy(out_np).to(device=embed_weight.device, dtype=embed_weight.dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="artifacts/v5.0-20261130/compact30720-rank-v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--w-ce", type=float, default=0.15)
    ap.add_argument("--extra-labels", action="store_true")
    ap.add_argument("--accum", type=int, default=32)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    tt_map = build_recipe_map(args.recipe)
    im_map = load_imatrix()

    # Load train-only 1600 captions (+ optional 256 structured 27B teacher labels)
    rows = [json.loads(l) for l in open("/tmp/v5_work/mmproj_train/train1600_640.jsonl") if l.strip()]
    rng = random.Random(args.seed)
    idx = list(range(len(rows))); rng.shuffle(idx)
    val_rows = [rows[i] for i in idx[:100]]
    train_rows = [rows[i] for i in idx[100:]]
    if args.extra_labels:
        val_ids = {r["id"] for r in val_rows}
        img_map = {r["id"]: r["image640"] for r in rows}
        added = 0
        for l in open("experiment_lab/runs/overnight-20261029/teacher-labels/labels.jsonl"):
            if not l.strip(): continue
            r = json.loads(l)
            if r["id"] not in val_ids and r["id"] in img_map:
                train_rows.append({"id": r["id"], "image640": img_map[r["id"]], "caption": r["caption"]})
                added += 1
        print(f"[{args.recipe}] added {added} extra 27B structured labels -> {len(train_rows)} train rows", flush=True)

    sys_prompt = pathlib.Path("experiment_lab/prompts/infer_system_prompt.txt").read_text().strip()
    proc = AutoProcessor.from_pretrained(args.base)
    tok = proc.tokenizer
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "描述图片内容。"}]}]
    prefix = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # Load teacher (frozen BF16) and student (FP32 shadow weights on quantized 150 LLM layers)
    teacher = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0").eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    student.config.use_cache = False
    for p in student.parameters(): p.requires_grad_(False)

    # Convert ONLY the 150 quantized LLM linear weights to FP32 trainable shadow weights!
    lm = student.model.language_model
    mods = attach_llm_ste(lm, tt_map, im_map)
    for m in mods:
        m.weight.data = m.weight.data.float()
        m.weight.requires_grad_(True)
        m.w_q = m.w_q.float()
    trainable = [m.weight for m in mods]

    pool = ThreadPoolExecutor(max_workers=args.threads)
    # Also quantize student's frozen embed_tokens to exact Q5_K during forward (keep original BF16 copy for saving!)
    orig_embed_bf16 = lm.embed_tokens.weight.detach().clone()
    lm.embed_tokens.weight.data.copy_(quantize_embed_once(orig_embed_bf16, im_map.get("token_embd.weight"), pool))

    t_q = time.time()
    refresh_all_llm(mods, pool)
    print(f"[{args.recipe}] attached {len(mods)} ExactImatrixLinear layers; refresh={(time.time()-t_q)*1000:.0f}ms; train={len(train_rows)} val={len(val_rows)}", flush=True)

    def prep_sample(r):
        im = Image.open(r["image640"]).convert("RGB")
        full_txt = prefix + r["caption"].strip() + "<|im_end|>"
        inp = proc(text=[full_txt], images=[im], return_tensors="pt")
        pref = proc(text=[prefix], images=[im], return_tensors="pt")
        im.close()
        cap_start = pref["input_ids"].shape[1]
        return {k: v.to("cuda:0") for k, v in inp.items()}, cap_start

    # Pre-cache validation inputs + teacher logits on CPU? Too big (30720 vocab), just run teacher with no_grad on val (100 samples ~4s!)
    T = 1.5
    @torch.no_grad()
    def eval_val():
        student.eval()
        kl_sum, ce_sum, n = 0.0, 0.0, 0
        for r in val_rows:
            inp, cap_s = prep_sample(r)
            t_out = teacher(**inp).logits[:, :-1, :].float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = student(**inp).logits[:, :-1, :].float()
            ids = inp["input_ids"][:, 1:]
            # KL on all non-image text tokens (last 400 tokens cover sys+user+caption, skip image pad tokens)
            # Identify text tokens: everything NOT equal to image_token_id (248056 or proc.image_token_id)
            img_tid = getattr(teacher.config, "image_token_id", -1)
            mask = (inp["input_ids"][:, :-1] != img_tid)
            if mask.any():
                t_sel, s_sel = t_out[mask], s_out[mask]
                kl = F.kl_div(F.log_softmax(s_sel / T, dim=-1), F.softmax(t_sel / T, dim=-1), reduction="batchmean") * (T * T)
            else:
                kl = torch.tensor(0.0, device="cuda:0")
            ce = F.cross_entropy(s_out[:, cap_s-1:, :].reshape(-1, s_out.size(-1)), ids[:, cap_s-1:].reshape(-1))
            kl_sum += kl.item(); ce_sum += ce.item(); n += 1
        return kl_sum / n, ce_sum / n

    k0, e0 = eval_val()
    print(f"[{args.recipe}] ep=0 EXACT_LLM val_kl={k0:.4f} val_ce={e0:.4f} score={k0 + args.w_ce*e0:.4f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    steps_per_ep = math.ceil(len(train_rows) / args.accum)
    total_steps = steps_per_ep * args.epochs
    warmup = max(6, int(total_steps * 0.08))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s+1)/warmup if s < warmup else 0.05 + 0.95*0.5*(1.0 + math.cos(math.pi*(s-warmup)/max(1,total_steps-warmup))))

    img_tid = getattr(teacher.config, "image_token_id", -1)
    best_score = k0 + args.w_ce * e0
    best_weights = [m.weight.detach().to(torch.bfloat16).cpu().clone() for m in mods]
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_rows)
        student.train()
        opt.zero_grad(set_to_none=True)
        for si, r in enumerate(train_rows):
            inp, cap_s = prep_sample(r)
            with torch.no_grad():
                t_out = teacher(**inp).logits[:, :-1, :].float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_out = student(**inp).logits[:, :-1, :].float()
            ids = inp["input_ids"][:, 1:]
            mask = (inp["input_ids"][:, :-1] != img_tid)
            t_sel, s_sel = t_out[mask], s_out[mask]
            loss_kl = F.kl_div(F.log_softmax(s_sel / T, dim=-1), F.softmax(t_sel / T, dim=-1), reduction="batchmean") * (T * T)
            loss_ce = F.cross_entropy(s_out[:, cap_s-1:, :].reshape(-1, s_out.size(-1)), ids[:, cap_s-1:].reshape(-1))
            loss = (loss_kl + args.w_ce * loss_ce) / args.accum
            loss.backward()
            if (si + 1) % args.accum == 0 or (si + 1) == len(train_rows):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sched.step()
                opt.zero_grad(set_to_none=True)
                refresh_all_llm(mods, pool)
        kv, ev = eval_val()
        sc = kv + args.w_ce * ev
        if sc < best_score:
            best_score = sc
            best_weights = [m.weight.detach().to(torch.bfloat16).cpu().clone() for m in mods]
        print(f"[{args.recipe}] ep={ep}/{args.epochs} EXACT_LLM val_kl={kv:.4f} val_ce={ev:.4f} score={sc:.4f} (best={best_score:.4f}) t={time.time()-t0:.0f}s", flush=True)

    pool.shutdown()
    # Restore original BF16 embed_tokens + best trained BF16 weights into clean HF model!
    lm.embed_tokens.weight.data.copy_(orig_embed_bf16)
    for m, bw in zip(mods, best_weights):
        m.weight.data = bw.to(device=m.weight.device, dtype=torch.bfloat16)
    strip_llm_ste(lm)
    student = student.to(torch.bfloat16).cpu()
    hf_out = out_dir / "best_hf"
    student.save_pretrained(hf_out, safe_serialization=True)
    for fn in ("config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "compact_metadata.json", "vocab_mapping.json", "LICENSE"):
        sp = pathlib.Path(args.base) / fn
        if sp.exists() and not (hf_out / fn).exists():
            shutil.copy2(sp, hf_out / fn)

    # Save exact tensor-type pin file for export
    (out_dir / "tensor_types.json").write_text(json.dumps(tt_map, indent=2))
    (out_dir / "summary.json").write_text(json.dumps({
        "recipe": args.recipe, "init_kl": k0, "init_ce": e0,
        "best_score": best_score, "final_kl": kv, "final_ce": ev, "elapsed_s": round(time.time()-t0, 1)
    }, indent=2))
    print(f"[{args.recipe}] SAVED best_hf!", flush=True)

if __name__ == "__main__":
    main()
