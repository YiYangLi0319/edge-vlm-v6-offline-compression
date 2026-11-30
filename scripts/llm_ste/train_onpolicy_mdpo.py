#!/usr/bin/env python3
"""On-Policy Factual mDPO + RPO-NLL + Token-KL + Bit-Exact libggml-base.so STE Trainer
for Qwen3.5-0.8B (30,720 compact vocab, 24 hybrid GDN+Attn layers).

Directly targets the primary accuracy bottleneck (Accuracy < 2: entity/color/direction/OCR
hallucinations) using 27B-verified on-policy preference pairs strictly from train.jsonl
(dev_overlap = 0, screen_overlap = 0), while protecting Fluency=2.0, Safety=2.0, and
zh_wiki PPL < 35.0 via an RPO NLL anchor, mDPO visual-grounding anchor, and token-level
KL trust region to the reference model.
"""
import argparse, copy, ctypes, json, math, pathlib, random, re, shlex, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import gguf

GGML_MAP = {"Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "IQ4_XS": 23}
SYS_PROMPT = (
    pathlib.Path("/path/to/project")
    / "experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/infer_system_prompt.md"
).read_text(encoding="utf-8")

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

def hf_to_gguf_name(hf_name: str):
    if not hf_name.startswith("layers."):
        return None
    parts = hf_name.split(".")
    bi = parts[1]
    rest = ".".join(parts[2:])
    return {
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
    }.get(rest)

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
            parts = name.split(".")
            parent = lm
            for p in parts[:-1]: parent = getattr(parent, p)
            wrap = ExactImatrixLinear(mod, GGML_MAP[tt_map[gn]], im_map.get(gn))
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

def build_prefix(processor):
    msgs = [
        {"role": "system", "content": SYS_PROMPT.strip()},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "描述图片内容。"}]},
    ]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

def build_inputs(processor, prefix: str, img: Image.Image, caption: str, device):
    full_text = prefix + caption.strip() + "<|im_end|>"
    p_inp = processor(text=[prefix], images=[img], return_tensors="pt")
    f_inp = processor(text=[full_text], images=[img], return_tensors="pt")
    prompt_len = int(p_inp["input_ids"].shape[1])
    f_inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in f_inp.items()}
    return f_inp, prompt_len

def forward_caption_stats(model, f_inp, prompt_len):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**f_inp)
    logits = out.logits[0, prompt_len - 1:-1, :].float()
    targets = f_inp["input_ids"][0, prompt_len:]
    logp_all = F.log_softmax(logits, dim=-1)
    tok_lp = logp_all.gather(1, targets[:, None]).squeeze(-1)
    return tok_lp.sum(), tok_lp.mean(), logp_all, int(targets.numel())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="artifacts/v5.0-20261130/compact30720-rank-v1")
    ap.add_argument("--init-sd", default="", help="Optional safetensors path (e.g. Soup-QAT merged master)")
    ap.add_argument("--tensor-types", required=True, help="JSON path mapping gguf tensor name -> quant type")
    ap.add_argument("--pairs", default="/tmp/v6_work/rft/verified_dpo_pairs.jsonl")
    ap.add_argument("--positives", default="/tmp/v6_work/rft/verified_pos2.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--beta-anc", type=float, default=0.10)
    ap.add_argument("--w-anc", type=float, default=0.25)
    ap.add_argument("--w-nll", type=float, default=0.35)
    ap.add_argument("--w-kl", type=float, default=0.60)
    ap.add_argument("--pos-ratio", type=float, default=0.5, help="Fraction of pure verified_pos2 anchor steps")
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--use-ste", action="store_true")
    ap.add_argument("--refresh-every", type=int, default=2, help="Refresh libggml-base.so every K optimizer steps")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = pathlib.Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    tt_map = json.loads(pathlib.Path(args.tensor_types).read_text())
    (out_dir / "tensor_types.json").write_text(json.dumps(tt_map, indent=2))

    # Strict zero-leakage guard
    dev_ids = {str(json.loads(l)["id"]) for l in open("experiment_lab/data/dev.jsonl") if l.strip()}
    scr_ids = {str(json.loads(l)["id"]) for l in open("experiment_lab/data/screen.jsonl") if l.strip()}
    pairs = [json.loads(l) for l in open(args.pairs) if l.strip()]
    positives = [json.loads(l) for l in open(args.positives) if l.strip()]
    assert not ({str(p["id"]) for p in pairs} & (dev_ids | scr_ids)), "LEAKAGE DETECTED in pairs!"
    assert not ({str(p["id"]) for p in positives} & (dev_ids | scr_ids)), "LEAKAGE DETECTED in positives!"

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(16, len(pairs) // 10)
    val_pairs = pairs[:n_val]
    tr_pairs = pairs[n_val:]
    val_ids = {str(p["id"]) for p in val_pairs}
    tr_pos = [p for p in positives if str(p["id"]) not in val_ids]
    print(f"[mDPO] tr_pairs={len(tr_pairs)} val_pairs={len(val_pairs)} tr_pos={len(tr_pos)} use_ste={args.use_ste}", flush=True)

    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    prefix = build_prefix(processor)
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).to(device)
    model.config.use_cache = False
    if args.init_sd:
        from safetensors.torch import load_file
        sd = load_file(args.init_sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[mDPO] loaded init_sd={args.init_sd} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters(): p.requires_grad_(False)

    # Freeze vision encoder & tied token_embd; train all language_model layer weights in FP32 shadow
    for p in model.parameters(): p.requires_grad_(False)
    for name, p in model.model.language_model.named_parameters():
        if name.startswith("layers.") and p.ndim >= 2:
            p.data = p.data.float()
            p.requires_grad_(True)

    im_map = load_imatrix() if args.use_ste else {}
    pool = ThreadPoolExecutor(max_workers=args.threads) if args.use_ste else None
    ste_mods = attach_llm_ste(model.model.language_model, tt_map, im_map) if args.use_ste else []
    for m in ste_mods:
        m.w_q = m.w_q.float()
    if args.use_ste:
        t0 = time.monotonic()
        refresh_all_llm(ste_mods, pool)
        print(f"[mDPO] attached {len(ste_mods)} ExactImatrixLinear layers; refresh={(time.monotonic()-t0)*1000:.0f}ms", flush=True)

    model.gradient_checkpointing_enable()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    blank_cache = {}
    def get_blank(size):
        if size not in blank_cache:
            blank_cache[size] = Image.new("RGB", size, (128, 128, 128))
        return blank_cache[size]

    @torch.no_grad()
    def eval_val():
        model.eval()
        margins, wins, kls, nlls = [], [], [], []
        for p in val_pairs:
            img = Image.open(p["image640"]).convert("RGB")
            fw, plw = build_inputs(processor, prefix, img, p["chosen"], device)
            fl, pll = build_inputs(processor, prefix, img, p["rejected"], device)
            img.close()
            lw, mw, lp_all, _ = forward_caption_stats(model, fw, plw)
            ll, ml, _, _ = forward_caption_stats(model, fl, pll)
            rw, _, rlp_all, _ = forward_caption_stats(ref_model, fw, plw)
            rl, _, _, _ = forward_caption_stats(ref_model, fl, pll)
            margin = float((lw - rw) - (ll - rl))
            raw_m = float(mw - ml)
            kl = float(F.kl_div(lp_all, rlp_all, reduction="batchmean", log_target=True))
            margins.append(margin); wins.append(1.0 if raw_m > 0 else 0.0); kls.append(kl); nlls.append(float(-mw))
        return {
            "val_margin": sum(margins)/len(margins),
            "val_win": sum(wins)/len(wins),
            "val_kl": sum(kls)/len(kls),
            "val_nll": sum(nlls)/len(nlls),
        }

    m0 = eval_val()
    print(f"[mDPO] ep=0 {json.dumps(m0)}", flush=True)
    best_score = -1e9
    best_sd = None

    opt_steps = 0
    t_start = time.monotonic()
    for ep in range(1, args.epochs + 1):
        model.train()
        # Interleave verified DPO pairs + pure verified_pos2 KL/NLL anchor samples
        schedule = [("pair", p) for p in tr_pairs]
        n_pos_add = int(len(tr_pairs) * args.pos_ratio)
        if n_pos_add > 0 and tr_pos:
            rng.shuffle(tr_pos)
            schedule += [("pos", p) for p in tr_pos[:n_pos_add]]
        rng.shuffle(schedule)
        opt.zero_grad()
        acc_cnt = 0
        for idx, (kind, item) in enumerate(schedule, 1):
            img = Image.open(item["image640"]).convert("RGB")
            if kind == "pair":
                fw, plw = build_inputs(processor, prefix, img, item["chosen"], device)
                fl, pll = build_inputs(processor, prefix, img, item["rejected"], device)
                img_sz = img.size
                img.close()
                with torch.no_grad():
                    rw, _, rlp_all, _ = forward_caption_stats(ref_model, fw, plw)
                    rl, _, _, _ = forward_caption_stats(ref_model, fl, pll)
                lw, mw, lp_all, _ = forward_caption_stats(model, fw, plw)
                ll, _, _, _ = forward_caption_stats(model, fl, pll)
                dpo_margin = (lw - rw) - (ll - rl)
                l_dpo = -F.logsigmoid(args.beta * dpo_margin)
                l_nll = -mw
                l_kl = F.kl_div(lp_all, rlp_all, reduction="batchmean", log_target=True)
                l_anc = torch.tensor(0.0, device=device)
                if args.w_anc > 0:
                    fb, plb = build_inputs(processor, prefix, get_blank(img_sz), item["chosen"], device)
                    with torch.no_grad():
                        rb, _, _, _ = forward_caption_stats(ref_model, fb, plb)
                    lb, _, _, _ = forward_caption_stats(model, fb, plb)
                    anc_margin = (lw - lb) - (rw - rb)
                    l_anc = -F.logsigmoid(args.beta_anc * anc_margin)
                loss = (l_dpo + args.w_anc * l_anc + args.w_nll * l_nll + args.w_kl * l_kl) / args.accum
                loss.backward()
            else:
                fw, plw = build_inputs(processor, prefix, img, item["caption"], device)
                img.close()
                with torch.no_grad():
                    _, _, rlp_all, _ = forward_caption_stats(ref_model, fw, plw)
                _, mw, lp_all, _ = forward_caption_stats(model, fw, plw)
                l_nll = -mw
                l_kl = F.kl_div(lp_all, rlp_all, reduction="batchmean", log_target=True)
                loss = (0.3 * l_nll + args.w_kl * l_kl) / args.accum
                loss.backward()

            acc_cnt += 1
            if acc_cnt >= args.accum or idx == len(schedule):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad()
                acc_cnt = 0
                opt_steps += 1
                if args.use_ste and (opt_steps % args.refresh_every == 0):
                    refresh_all_llm(ste_mods, pool)

        if args.use_ste:
            refresh_all_llm(ste_mods, pool)
        me = eval_val()
        # Selection score: reward margin + win rate, penalize excessive KL drift (>0.08)
        sel = me["val_margin"] * 0.2 + me["val_win"] * 2.0 - max(0.0, me["val_kl"] - 0.08) * 5.0
        print(f"[mDPO] ep={ep}/{args.epochs} {json.dumps(me)} sel={sel:.4f} t={time.monotonic()-t_start:.0f}s", flush=True)
        if sel > best_score:
            best_score = sel
            best_sd = {k: v.detach().to(torch.bfloat16).cpu().clone() for k, v in model.state_dict().items() if not k.endswith(".w_q")}

    if args.use_ste:
        strip_llm_ste(model.model.language_model)
        pool.shutdown(wait=True)
    if best_sd is not None:
        model.to(torch.bfloat16)
        model.load_state_dict(best_sd, strict=False)
    else:
        model.to(torch.bfloat16)
    save_dir = out_dir / "best_hf"
    model.save_pretrained(save_dir, safe_serialization=True)
    for f in pathlib.Path(args.base).iterdir():
        if f.is_file() and f.name != "model.safetensors" and not (save_dir / f.name).exists():
            shutil.copy2(f, save_dir / f.name)
    print(f"[mDPO] SAVED {save_dir}!", flush=True)

if __name__ == "__main__":
    main()
