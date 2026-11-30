#!/usr/bin/env python3
"""Quantize trained mmproj-bf16.gguf matching exact recipe + copying v4.0's exact posembd32 & F16 patch_embd."""
import re, struct, subprocess, sys
from pathlib import Path
import numpy as np
import gguf

ALIGN = 32

def read_header(path: Path):
    with path.open('rb') as f:
        magic = f.read(4)
        ver, nt, nk = struct.unpack('<IQQ', f.read(20))
        def rs():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n)
        def skip(t):
            fixed = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if t in fixed: f.seek(fixed[t], 1)
            elif t == 8: rs()
            elif t == 9:
                at, n = struct.unpack('<IQ', f.read(12))
                for _ in range(n): skip(at)
        kvs = []
        for _ in range(nk):
            key = rs(); ty = struct.unpack('<I', f.read(4))[0]
            s = f.tell(); skip(ty); kvs.append((key, ty, s, f.tell()))
        tensors = []
        for _ in range(nt):
            name = rs(); nd = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            ty, off = struct.unpack('<IQ', f.read(12))
            tensors.append([name, dims, ty, off])
        end = f.tell()
    assert magic == b'GGUF'
    return ver, nt, nk, kvs, tensors, end

def write_types(src: Path, dst: Path, recipe: str):
    _, _, _, _, tensors, _ = read_header(src)
    lines = []
    for name, dims, ty, _ in tensors:
        n = name.decode()
        m = re.match(r'v\.blk\.(\d+)\.', n)
        if n in ('mm.0.weight', 'mm.2.weight'):
            t = 'Q4_K' if 'mmq4k' in recipe else 'Q5_K'
        elif m and n.endswith('.weight') and '.ln' not in n:
            bi = int(m.group(1))
            is_attn = ('.attn_' in n)
            if recipe in ('exact_q3k', 'exact_q3k_mmq4k', 'qat_q3k', 'qat_q3k_mmq4k'):
                t = 'Q3_K'
            elif recipe in ('exact_mix8', 'qat_mix8'):
                t = 'Q3_K' if 2 <= bi <= 9 else 'Q4_K'
            elif recipe in ('exact_ffn_q3k', 'exact_ffn_q3k_mmq4k'):
                t = 'Q4_K' if is_attn else 'Q3_K'
            else:
                t = 'Q4_K'
        elif n in ('v.patch_embd.weight', 'v.patch_embd.weight.1'):
            t = 'F16'
        else:
            t = 'F32'
        lines.append('^' + re.escape(n) + '$=' + t)
    dst.write_text('\n'.join(lines) + '\n')

def finish(src: Path, dst: Path, v40_ref: Path):
    # Extract exact v.position_embd.weight raw bytes from v4.0 mmproj (since pos_embed is frozen!)
    r_ref = gguf.GGUFReader(str(v40_ref))
    pos_t = [t for t in r_ref.tensors if t.name == "v.position_embd.weight"][0]
    pos_bytes = bytes(pos_t.data)
    pos_dims = [int(d) for d in pos_t.shape] # [768, 1024]

    data = src.read_bytes()
    ver, nt, nk, kvs, tensors, end = read_header(src)
    payload = data[(end + ALIGN - 1) // ALIGN * ALIGN:]
    order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
    blobs = {}
    for pos, i in enumerate(order):
        start = tensors[i][3]
        stop = tensors[order[pos + 1]][3] if pos + 1 < len(order) else len(payload)
        name, dims, ty = tensors[i][0], tensors[i][1], tensors[i][2]
        blob = payload[start:stop]
        if name in (b'v.patch_embd.weight', b'v.patch_embd.weight.1') and ty == 0:
            arr = np.frombuffer(blob[: int(np.prod(dims)) * 4], dtype='<f4')
            blob = arr.astype('<f2').tobytes()
            tensors[i][2] = 1
        if name == b'v.position_embd.weight':
            blob = pos_bytes
            tensors[i][1] = pos_dims
            tensors[i][2] = 0
        blobs[i] = blob + b'\x00' * ((-len(blob)) % ALIGN)
    cursor = 0
    for i in order:
        tensors[i][3] = cursor
        cursor += len(blobs[i])
    header = bytearray(data[:24])
    struct.pack_into('<Q', header, 8, nt)
    struct.pack_into('<Q', header, 16, nk)
    for key, ty, start, stop in kvs:
        header += struct.pack('<Q', len(key)) + key + struct.pack('<I', ty) + data[start:stop]
    for name, dims, ty, off in tensors:
        header += struct.pack('<Q', len(name)) + name + struct.pack('<I', len(dims))
        for d in dims: header += struct.pack('<Q', d)
        header += struct.pack('<I', ty) + struct.pack('<Q', off)
    header += b'\x00' * ((-len(header)) % ALIGN)
    with dst.open('wb') as f:
        f.write(header)
        for i in order: f.write(blobs[i])
    print(f'{src.name} -> {dst} ({dst.stat().st_size:,} B)', flush=True)

def main():
    bf16 = Path(sys.argv[1])
    recipe = sys.argv[2]
    out = Path(sys.argv[3])
    v40_ref = Path('/path/to/project/artifacts/vocab384-master-20261118-v1/mmproj-v4.0.gguf')
    qbin = '/path/to/project/runtime/bin/llama-quantize'
    types_f = out.with_suffix('.types.txt')
    step1 = out.with_suffix('.step1.gguf')
    write_types(bf16, types_f, recipe)
    base_q = 'Q3_K' if 'q3k' in recipe else 'Q4_K'
    subprocess.run([qbin, '--tensor-type-file', str(types_f), str(bf16), str(step1), base_q, '16'],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finish(step1, out, v40_ref)
    step1.unlink(missing_ok=True)

if __name__ == '__main__':
    main()
