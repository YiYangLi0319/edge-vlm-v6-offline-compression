#!/usr/bin/env python3
"""Rebuild the shipped v4.0 mmproj (62,446,432 B) from the BF16 master.

Recipe
  v.blk.<il>.{attn_out,attn_qkv,ffn_down,ffn_up}.weight = Q4_K   (48 tensors)
  mm.0.weight, mm.2.weight                             = Q5_K   (projector)
  v.patch_embd.weight[.1]                              = F16
  everything else                                      = F32 / BF16 as in the master
  v.position_embd.weight                               -> 32x32 exact grid (F32)

Step 1 quantizes from the master (all 154 tensors are pinned explicitly, so no
k-quant mixture rule can silently change a type).  Step 2 halves the two 4-D
patch_embd tensors to F16 and swaps the 48x48 position grid for the 32x32 grid the
runtime produces with ggml_interpolate (ALIGN_CORNERS) for a 640 px input.

usage:
  rebuild_mmproj_v4.py types OUT_TYPES.txt
  llama-quantize --tensor-type-file OUT_TYPES.txt mmproj-BF16.gguf step1.gguf Q4_K 16
  rebuild_mmproj_v4.py finish step1.gguf posembd32.bin OUT.gguf

Set POSEMBD_SIDE=40 with a 40x40 grid to build the alternative (unshipped) 40c variant.
"""
import re
import struct
import sys

import numpy as np

ALIGN = 32


def read_header(path):
    from pathlib import Path
    path = Path(path)
    with path.open('rb') as f:
        magic = f.read(4)
        ver, nt, nk = struct.unpack('<IQQ', f.read(20))

        def rs():
            n = struct.unpack('<Q', f.read(8))[0]
            return f.read(n)

        def skip(t):
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t in fixed:
                f.seek(fixed[t], 1)
            elif t == 8:
                rs()
            elif t == 9:
                at, n = struct.unpack('<IQ', f.read(12))
                for _ in range(n):
                    skip(at)

        kvs = []
        for _ in range(nk):
            key = rs()
            ty = struct.unpack('<I', f.read(4))[0]
            start = f.tell()
            skip(ty)
            kvs.append((key, ty, start, f.tell()))
        tensors = []
        for _ in range(nt):
            name = rs()
            nd = struct.unpack('<I', f.read(4))[0]
            dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
            ty, off = struct.unpack('<IQ', f.read(12))
            tensors.append([name, dims, ty, off])
        end = f.tell()
    if magic != b'GGUF':
        raise SystemExit('not a GGUF file')
    return ver, nt, nk, kvs, tensors, end


def write_types(src, dst):
    _, _, _, _, tensors, _ = read_header(src)
    lines = []
    for name, dims, ty, _ in tensors:
        n = name.decode()
        if n in ('mm.0.weight', 'mm.2.weight'):
            t = 'Q5_K'
        elif re.match(r'v\.blk\.\d+\.', n) and n.endswith('.weight'):
            t = 'Q4_K'
        elif n in ('v.patch_embd.weight', 'v.patch_embd.weight.1'):
            t = 'F16'
        else:
            t = 'F32'
        lines.append('^' + re.escape(n) + '$=' + t)
    open(dst, 'w').write('\n'.join(lines) + '\n')
    print(f'{dst}: {len(lines)} tensor types')


def finish(src, raw, dst, side: int = 32):
    import pathlib
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    grid = np.fromfile(raw, dtype='<f4')
    if grid.size % (side * side):
        raise SystemExit(f'raw file is not a {side}x{side} grid')
    n_embd = grid.size // (side * side)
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
            tensors[i][1] = [n_embd, side * side]
            tensors[i][2] = 0
            blob = grid.astype('<f4').tobytes()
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
        for d in dims:
            header += struct.pack('<Q', d)
        header += struct.pack('<I', ty) + struct.pack('<Q', off)
    header += b'\x00' * ((-len(header)) % ALIGN)
    with dst.open('wb') as f:
        f.write(header)
        for i in order:
            f.write(blobs[i])
    print(f'{src.name} -> {dst.name} {dst.stat().st_size:,} B')


if __name__ == '__main__':
    if sys.argv[1] == 'types':
        write_types(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'finish':
        import os
        finish(sys.argv[2], sys.argv[3], sys.argv[4], int(os.environ.get('POSEMBD_SIDE', '32')))
    else:
        raise SystemExit(__doc__)
