"""Rank-only vocab compaction: identical to compact_vocab but token selection is driven
purely by the original BPE merge rank (no corpus frequencies, no eval-set peeking).

The AutoProcessor round-trip check is skipped: this venv has no torchvision, and the
processor classes are irrelevant to llama.cpp/GGUF (tokenizer checks still run).
"""
import sys

import transformers

import experiment_lab.compact_vocab as CV


class _SkipProcessor:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        return None


transformers.AutoProcessor = _SkipProcessor

_orig = CV.choose_tokens
CV.choose_tokens = lambda data, target, frequencies: _orig(data, target, {})
sys.argv = ["compact_vocab"] + sys.argv[1:]
CV.main()
