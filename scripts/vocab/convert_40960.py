"""convert_compact clone for the 57k->40,960 prune.

The BPE pre-tokenizer fingerprint must be computed on the ORIGINAL tokenizer (the compact
remapping necessarily changes it); the target model dir still provides tokenizer.json/config.

Paths come from --root / $EDGE_VLM_ROOT (default: dirname of this script is treated as
repro/vocab, so ROOT = two levels up):
  $EDGE_VLM_ROOT                project root
  $EDGE_VLM_CONVERTER           llama.cpp HF->GGUF converter checkout
  $EDGE_VLM_ORIGINAL_TOKENIZER  dir holding the ORIGINAL tokenizer.json
Usage
  EDGE_VLM_ROOT=/path/to/project python3 convert_40960.py out.gguf <model-dir-name-under-models>
"""
import os
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get('EDGE_VLM_ROOT', here.parents[2] if len(here.parents) > 2 else here))
repo = pathlib.Path(os.environ.get(
    'EDGE_VLM_CONVERTER', ROOT / 'research/2026-10-29/sources/llama-converter'))
orig_tok_dir = pathlib.Path(os.environ.get(
    'EDGE_VLM_ORIGINAL_TOKENIZER', ROOT / 'models/student-hf'))
sys.path[:0] = [str(repo), str(repo / 'gguf-py')]

from transformers import AutoTokenizer
from conversion.base import TextModel

original_fn = TextModel.get_vocab_base_pre
original_tok = AutoTokenizer.from_pretrained(str(orig_tok_dir), local_files_only=True)


def verified_pre(self, tokenizer):
    result = original_fn(self, original_tok)
    if result != 'qwen35':
        raise ValueError('Unexpected source pre-tokenizer: ' + result)
    return result


TextModel.get_vocab_base_pre = verified_pre

import convert_hf_to_gguf  # noqa: E402

sys.argv = ['convert_hf_to_gguf.py', str(ROOT / 'models' / sys.argv[2]),
            '--outfile', sys.argv[1], '--outtype', 'bf16', '--no-mtp']
convert_hf_to_gguf.main()
