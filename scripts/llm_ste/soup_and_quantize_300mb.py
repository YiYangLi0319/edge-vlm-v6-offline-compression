import json, os, re, shutil, subprocess, sys, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from concurrent.futures import ThreadPoolExecutor

BASE = Path("/path/to/project")
ORIG = BASE / "artifacts/v5.0-20261130/compact30720-rank-v1"
STE_DIR = Path("/tmp/v6_work/llm_ste/v6_llm_248_acc")
WORK = Path("/tmp/v6_work/acc25_sweep")
IMAT = str(BASE / "experiment_lab/runs/quality-r4/official-ppl-20261118-v1/ppl-attribution-v1/imatrix-out.gguf")
QBIN = str(BASE / "runtime/bin/llama-quantize")
REPO = str(BASE / "research/2026-10-29/sources/llama-converter")
PPL_DIR = str(BASE / "experiment_lab/runs/quality-r4/official-ppl-20261118-v1")

base_tt = json.loads((STE_DIR / "tensor_types.json").read_text())
bf16_a25 = WORK / "acc_a25-bf16.gguf"

# Also build acc_a40 BF16 once
bf16_a40 = WORK / "acc_a40-bf16.gguf"
if not bf16_a40.exists():
    orig_sd = load_file(str(ORIG / "model.safetensors"))
    ste_sd  = load_file(str(STE_DIR / "best_hf/model.safetensors"))
    hf = WORK / "acc_a40_hf"
    hf.mkdir(parents=True, exist_ok=True)
    merged = {k: ((v.float()*0.6 + ste_sd[k].float()*0.4).to(v.dtype) if (k in ste_sd and v.shape==ste_sd[k].shape and v.dtype.is_floating_point) else v) for k, v in orig_sd.items()}
    save_file(merged, str(hf / "model.safetensors"))
    for f in ORIG.iterdir():
        if f.name != "model.safetensors" and f.is_file(): shutil.copy2(f, hf / f.name)
    conv_code = (
        f"import sys; sys.path[:0] = [{REPO!r}, {REPO + '/gguf-py'!r}]; "
        f"from conversion.base import TextModel; TextModel.get_vocab_base_pre = lambda self, tok: 'qwen35'; "
        f"import convert_hf_to_gguf; "
        f"sys.argv = ['convert_hf_to_gguf.py', {str(hf)!r}, '--outfile', {str(bf16_a40)!r}, '--outtype', 'bf16', '--no-mtp']; "
        f"convert_hf_to_gguf.main()"
    )
    subprocess.run([str(BASE / "runtime/train-python.sh"), "-c", conv_code], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.rmtree(hf, ignore_errors=True)

# 5 middle ssm_out -> Q3_K gives -1.40 MB; + token_embd IQ4_XS (-4.92 MB) = -6.32 MB -> 241.74 MB + 58.22 = 299.96 MB!
ssm5 = [f"blk.{b}.ssm_out.weight" for b in (9, 10, 14, 17, 18)]
# For 237.5 MB (+62.45 MB untouched v4.0 mmproj = 299.95 MB): need -10.52 MB from 248.06 MB
# token_embd IQ4_XS (-4.92) + 10 mid ssm_out Q3_K (-2.80) = -7.72 MB; need 2.80 MB more:
ssm10 = [f"blk.{b}.ssm_out.weight" for b in (2, 4, 5, 6, 8, 9, 10, 14, 16, 17)]
# 8 mid ffn_gate/up Q3_K -> Q2_K saves 8 * 0.37 = 2.96 MB! (middle layers 8,9,10,12,13,14,16,17)
ffn8_q2k = [f"blk.{b}.ffn_gate.weight" for b in (8, 9, 10, 12, 13, 14, 16, 17)]
# Alternative: 10 mid ssm_out Q3_K + 4 mid attn_qkv Q3_K->Q2_K (blk.9,10,12,14 = 4*0.64 = 2.56 MB) + 1 ssm_out(18) = -10.56 MB!
qkv4_q2k = [f"blk.{b}.attn_qkv.weight" for b in (9, 10, 12, 14)]

configs = [
    ("c1_a25_24174_ssm5",   bf16_a25, "IQ4_XS", {k: "Q3_K" for k in ssm5}),
    ("c2_a40_24174_ssm5",   bf16_a40, "IQ4_XS", {k: "Q3_K" for k in ssm5}),
    ("c3_a25_2374_ffn8q2",  bf16_a25, "IQ4_XS", {**{k: "Q3_K" for k in ssm10}, **{k: "Q2_K" for k in ffn8_q2k}}),
    ("c4_a25_2375_qkv4q2",  bf16_a25, "IQ4_XS", {**{k: "Q3_K" for k in ssm10 + ["blk.18.ssm_out.weight"]}, **{k: "Q2_K" for k in qkv4_q2k}}),
]

built = []
for name, bf16, emb_ty, ov in configs:
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    qout = d / "model-q.gguf"
    tt = dict(base_tt); tt.update(ov)
    (d / "recipe.json").write_text(json.dumps({"emb": emb_ty, "tt": tt}, indent=2))
    args = [QBIN, "--token-embedding-type", emb_ty, "--imatrix", IMAT]
    for tn, ty in tt.items():
        args += ["--tensor-type", f"^{re.escape(tn)}$={ty}"]
    args += [str(bf16), str(qout), "Q3_K_S", "16"]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    built.append((name, d, qout))

def run_ppl(item):
    idx, (name, d, qout) = item
    gpu = idx % 4
    pdir = d / "ppl"
    pdir.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [
        str(BASE / "runtime/train-python.sh"), "official/compute_ppl.py",
        "--models", str(qout),
        "--data-file", "official/zh_wiki.raw",
        "--output-dir", str(pdir),
        "--llama-bin", str(BASE / "runtime/bin/llama-perplexity"),
        "--threads", "4", "--use-gpu",
    ]
    subprocess.run(cmd, cwd=PPL_DIR, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    line = (pdir / "ppl_summary.csv").read_text().strip().splitlines()[-1]
    parts = line.split(",")
    sz = qout.stat().st_size
    ppl = parts[3] if len(parts) > 3 else "?"
    t58 = (sz + 58215936) / 1e6
    t62 = (sz + 62446432) / 1e6
    mark = "PASS<35" if (ppl != "?" and float(ppl) < 35.0) else "FAIL>=35"
    return f"  {name:22s} | {sz:,} B ({sz/1e6:6.2f} MB) | +58.22={t58:6.2f} MB | +62.45={t62:6.2f} MB | PPL={ppl:7s} ({mark})"

with ThreadPoolExecutor(max_workers=4) as ex:
    for msg in ex.map(run_ppl, enumerate(built)):
        print(msg, flush=True)
