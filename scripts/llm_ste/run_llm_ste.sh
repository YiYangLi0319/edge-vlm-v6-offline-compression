#!/usr/bin/env bash
set -euo pipefail
GPU="$1"; RECIPE="$2"; EPOCHS="$3"; LR="$4"; WCE="$5"; EXTRA="${6:-}"
cd /path/to/project
CUDA_LIBDIR=$(dirname "$(ldconfig -p | awk '/libcuda\.so\.1 /{print $NF; exit}')")
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONHOME=/path/to/edge_vlm/rootfs/usr
export PYTHONPATH=/path/to/project/runtime/train-venv/lib/python3.12/site-packages:/path/to/data_ssd/envs/agent-week1/lib/python3.12/site-packages:/path/to/project/third_party/llama.cpp/gguf-py:/path/to/project
PY="/path/to/edge_vlm/rootfs/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 --library-path $CUDA_LIBDIR:/path/to/edge_vlm/rootfs/usr/lib/x86_64-linux-gnu /path/to/edge_vlm/rootfs/usr/bin/python3.12"
OUT="/tmp/v6_work/llm_ste/${RECIPE}"
$PY /tmp/v6_work/llm_ste/train_exact_llm_ste.py --out "$OUT" --recipe "$RECIPE" --epochs "$EPOCHS" --lr "$LR" --w-ce "$WCE" --accum 32 --threads 10 $EXTRA

echo "[$RECIPE] Exporting 320-tensor BF16 GGUF..."
runtime/train-python.sh - "$OUT" <<'PY'
import json, re, subprocess, sys
from pathlib import Path
out = Path(sys.argv[1])
repo = "/path/to/project/research/2026-10-29/sources/llama-converter"
sys.path[:0] = [repo, repo + "/gguf-py"]
from conversion.base import TextModel
TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen35"
import convert_hf_to_gguf
bf16 = out / "model-bf16.gguf"
sys.argv = ["convert_hf_to_gguf.py", str(out / "best_hf"), "--outfile", str(bf16), "--outtype", "bf16", "--no-mtp"]
convert_hf_to_gguf.main()

tt = json.loads((out / "tensor_types.json").read_text())
imatrix = "/path/to/project/experiment_lab/runs/quality-r4/official-ppl-20261118-v1/ppl-attribution-v1/imatrix-out.gguf"
qbin = "/path/to/project/runtime/bin/llama-quantize"
args = [qbin, "--token-embedding-type", "Q5_K", "--imatrix", imatrix]
for name, ty in tt.items():
    args += ["--tensor-type", f"^{re.escape(name)}$={ty}"]
qout = out / "model-q.gguf"
args += [str(bf16), str(qout), "Q3_K_S", "16"]
subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
bf16.unlink(missing_ok=True)
print(f"QUANTIZED {qout} -> {qout.stat().st_size:,} B ({qout.stat().st_size/1e6:.2f} MB)", flush=True)
PY

echo "[$RECIPE] Running official compute_ppl.py..."
cd /path/to/project/experiment_lab/runs/quality-r4/official-ppl-20261118-v1
rm -rf "$OUT/ppl"; mkdir -p "$OUT/ppl"
/path/to/project/runtime/train-python.sh official/compute_ppl.py   --models "$OUT/model-q.gguf" --data-file official/zh_wiki.raw --output-dir "$OUT/ppl"   --llama-bin /path/to/project/runtime/bin/llama-perplexity   --threads 8 > "$OUT/ppl/run.log" 2>&1
echo "=== DONE $RECIPE: $(stat -c%s $OUT/model-q.gguf) B | $(tail -n 1 $OUT/ppl/ppl_summary.csv) ==="
