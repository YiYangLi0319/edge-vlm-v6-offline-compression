import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path('/path/to/project')
Q = ROOT / 'experiment_lab/runs/quality-r4'
KIT = Q / 'official-eval640-20261111-v1/kit'
A = ROOT / 'artifacts/vocab384-master-20261118-v1'
CLI = str(ROOT / 'runtime/bin/llama-mtmd-cli')

NO_THINK = (
    "{%- if messages[0]['role']=='system' %}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' -}}{%- endif %}"
    "{%- for message in messages %}{%- if message['role']=='user' %}"
    "{{- '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' -}}{%- endif %}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' -}}{%- endif %}")
SYSTEM = (KIT / 'data/prompts/infer_system_prompt.md').read_text(encoding='utf-8')

arm, model, mm, out_jsonl, gpu, shard_idx, num_shards = sys.argv[1:8]
shard_idx, num_shards = int(shard_idx), int(num_shards)

ids = sorted({p.name for p in (A / 'judge397-out' / 'v40').iterdir() if p.is_dir()}, key=lambda x: int(x))
my_ids = [rid for i, rid in enumerate(ids) if i % num_shards == shard_idx]

ENV = dict(
    os.environ,
    CUDA_VISIBLE_DEVICES=gpu,
    LD_LIBRARY_PATH=str(ROOT / 'runtime/bin') + ':' + str(ROOT / 'runtime/native-toolchain/lib'),
    GGML_BACKEND_DIR=str(ROOT / 'runtime/bin'),
)
out_p = Path(out_jsonl)
out_p.parent.mkdir(parents=True, exist_ok=True)
t0 = time.monotonic()
with out_p.open('w') as fh:
    for k, rid in enumerate(my_ids, 1):
        img = A / 'dev640' / rid / 'input640.png'
        argv = [CLI, '-m', model, '-mm', mm, '--image', str(img),
                '-sys', SYSTEM, '-p', '描述图片内容。', '-n', '128',
                '--temp', '0', '--top-p', '1', '--top-k', '1', '--min-p', '0',
                '--repeat-penalty', '1', '--seed', '42', '-t', '4',
                '--jinja', '--chat-template', NO_THINK, '-e',
                '-ngl', '99', '--mmproj-offload']
        t = time.monotonic()
        p = subprocess.run(argv, capture_output=True, text=True, errors="replace", env=ENV, timeout=600)
        dt = time.monotonic() - t
        out = p.stdout
        marker = out.rfind('<|im_start|>assistant')
        pred = out[marker:].split('<|im_end|>')[0] if marker >= 0 else out
        pred = pred.replace('<|im_start|>assistant', '').replace('<think>', '').replace('</think>', '').strip()
        row = {
            'image_id': rid, 'arm': arm, 'model': model, 'mmproj': mm,
            'exit_code': p.returncode, 'wall_seconds': round(dt, 2),
            'prediction': pred,
        }
        fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        fh.flush()
        if k % 25 == 0 or k == len(my_ids):
            print(f'[{arm} s{shard_idx}/gpu{gpu}] {k}/{len(my_ids)} {dt:.2f}s rc={p.returncode}', flush=True)
print(f'DONE {arm} shard {shard_idx}: {len(my_ids)} imgs in {time.monotonic()-t0:.0f}s', flush=True)
