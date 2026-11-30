#!/usr/bin/env python3
"""Quantize v6 high-precision compact mmproj recipes + copy v4.0 exact posembd32 & F16 patch_embd."""
import re, subprocess, sys
from pathlib import Path
sys.path.insert(0, '/tmp/v5_work/exact_ggml_ste')
from quant_mmproj_v5_exact import read_header, finish

def main():
    bf16 = Path(sys.argv[1])
    recipe = sys.argv[2]
    out = Path(sys.argv[3])
    v40_ref = Path('/path/to/project/artifacts/vocab384-master-20261118-v1/mmproj-v4.0.gguf')
    qbin = '/path/to/project/runtime/bin/llama-quantize'
    _, _, _, _, tensors, _ = read_header(bf16)
    lines = []
    for name, dims, ty, _ in tensors:
        n = name.decode()
        m = re.match(r'v\.blk\.(\d+)\.', n)
        if n in ('mm.0.weight', 'mm.2.weight'):
            t = 'Q4_K' if 'mmq4k' in recipe else 'Q5_K'
        elif m and n.endswith('.weight') and '.ln' not in n:
            bi = int(m.group(1))
            is_attn = ('.attn_' in n)
            if recipe in ('exact_iq4xs', 'exact_iq4xs_mmq4k'):
                t = 'IQ4_XS'
            elif recipe == 'exact_mid4_q3k':
                t = 'Q3_K' if 4 <= bi <= 7 else 'Q4_K'
            elif recipe == 'exact_mid4_ffn_mmq4k':
                t = 'Q3_K' if (4 <= bi <= 7 and not is_attn) else 'Q4_K'
            else:
                t = 'Q4_K'
        elif n in ('v.patch_embd.weight', 'v.patch_embd.weight.1'):
            t = 'F16'
        else:
            t = 'F32'
        lines.append('^' + re.escape(n) + '$=' + t)
    types_f = out.with_suffix('.types.txt')
    step1 = out.with_suffix('.step1.gguf')
    types_f.write_text('\n'.join(lines) + '\n')
    base_q = 'IQ4_XS' if 'iq4xs' in recipe else 'Q4_K'
    subprocess.run([qbin, '--tensor-type-file', str(types_f), str(bf16), str(step1), base_q, '16'],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finish(step1, out, v40_ref)
    step1.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
