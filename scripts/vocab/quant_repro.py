"""Rebuild the shipped quantization exactly (the 284-pin recipe) from a BF16 master.

Paths resolve from $EDGE_VLM_ROOT (default: this file's directory, since
model_tensor_pins.json and the imatrix note ship in repro/vocab). Override individually:
  $LLAMA_QUANTIZE  llama-quantize binary
  $IMATRIX         activation-statistics imatrix (sha256 d819c9ef…, required input)

Usage
  EDGE_VLM_ROOT=/path/to/project python3 quant_repro.py model-36864-bf16.gguf out.gguf
"""
import json
import os
import pathlib
import subprocess
import sys

here = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get('EDGE_VLM_ROOT', here))
PINS = (here / 'model_tensor_pins.json') if (here / 'model_tensor_pins.json').exists() \
    else ROOT / 'artifacts/vocab384-master-20261118-v1/model_tensor_pins.json'
QUANTIZE = pathlib.Path(os.environ.get('LLAMA_QUANTIZE', ROOT / 'runtime/bin/llama-quantize'))
IMATRIX = pathlib.Path(os.environ.get(
    'IMATRIX',
    ROOT / 'experiment_lab/runs/quality-r4/official-ppl-20261118-v1/ppl-attribution-v1/imatrix-out.gguf'))

pins = json.loads(PINS.read_text())

src, out = sys.argv[1], sys.argv[2]
argv = [str(QUANTIZE),
        '--token-embedding-type', 'Q5_K',
        '--imatrix', str(IMATRIX)]
for name, typ in pins.items():
    if name.endswith('.weight'):
        argv += ['--tensor-type', f'^{name.replace(".", chr(92) + ".")}$={typ}']
argv += [src, out, 'Q3_K_S', '16']
print('pins', sum(1 for n in pins if n.endswith('.weight')), 'configs', len(pins), flush=True)
print(' '.join(argv[:8]), '...', flush=True)
subprocess.run(argv, check=True)
print('size', pathlib.Path(out).stat().st_size, flush=True)
