#!/usr/bin/env bash
set -euo pipefail
GPU="$1"; RECIPE="$2"; EPOCHS="$3"; LR="$4"
cd /path/to/project
CUDA_LIBDIR=$(dirname "$(ldconfig -p | awk '/libcuda\.so\.1 /{print $NF; exit}')")
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONHOME=/path/to/edge_vlm/rootfs/usr
export PYTHONPATH=/path/to/project/runtime/train-venv/lib/python3.12/site-packages:/path/to/data_ssd/envs/agent-week1/lib/python3.12/site-packages:/path/to/project/third_party/llama.cpp/gguf-py:/path/to/project
PY="/path/to/edge_vlm/rootfs/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 --library-path $CUDA_LIBDIR:/path/to/edge_vlm/rootfs/usr/lib/x86_64-linux-gnu /path/to/edge_vlm/rootfs/usr/bin/python3.12"
OUT="/tmp/v6_work/mmproj/${RECIPE}"
$PY /tmp/v6_work/mmproj/distill_exact_mmproj_v6.py --out "$OUT" --recipe "$RECIPE" --epochs "$EPOCHS" --lr "$LR" --batch 8 --accum 8 --threads 14
$PY third_party/llama.cpp/convert_hf_to_gguf.py "$OUT/best_hf" --mmproj --outtype bf16 --outfile "$OUT/mmproj-bf16.gguf"
runtime/train-python.sh /tmp/v6_work/mmproj/quant_mmproj_v6.py "$OUT/mmproj-bf16.gguf" "$RECIPE" "$OUT/mmproj-q.gguf"
rm -rf "$OUT/best_hf"
echo "=== DONE $RECIPE -> $(ls -lh $OUT/mmproj-q.gguf) ==="
