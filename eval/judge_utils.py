"""ReST 风格自我蒸馏：模型自己采样多条，397B 挑最好的那条做 SFT 标签。

为什么不是完整 RL：
  - 奖励不可导（397B 打分是黑盒），PPO/GRPO 每次更新需 batch×G 条采样+评分
    单条 ~31s（生成 6s + 裁判 25s），一个有效 update 要数小时
  - 奖励已饱和（v3.2c 81% 满分），可优化空间只有 19%
  - 瓶颈是"0.8B 看不清"，不是"不知道怎么说"

ReST 的好处：
  - 不需要反向传播奖励，避开不可导
  - 保留的样本来自模型自身输出分布（比外部教师更对齐）
  - 天然的"只学好样本"

流程：
  阶段1 (采样) 对训练集每张图采样 G 条（temperature>0），存盘
  阶段2 (评分) 用 397B 裁判评分，取 top-1
  阶段3 (训练) SFT 到 top-1 标签上

阶段1 和 2 可并行：边采样边评分。
"""
import sys, json, time, random, argparse, base64, urllib.request
from pathlib import Path

ROOT = Path('/path/to/project')
sys.path.insert(0, str(ROOT))

BASE = ROOT / 'experiment_lab/runs/quality-r4/factual-labels1600-20261116-v1'
OUT = ROOT / 'experiment_lab/runs/quality-r4/rest-distill-20261120-v1'
JUDGE_URL = 'http://127.0.0.1:8397/v1/chat/completions'


def load_judge_env():
    import ast, hashlib, re
    kit = (ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/eval.py').read_text()
    names = {'digest', 'clean', 'unique_json_fields', 'repair_json_quotes',
             'parse_scores', 'total_score', 'scoring_spec', 'fingerprint'}
    tree = ast.parse(kit)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = {'json': json, 'hashlib': hashlib, 're': re,
           'DIMENSIONS': ('Safety', 'Fluency', 'Integrity', 'Accuracy')}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'kit/eval.py', 'exec'), env)
    return env


def judge(prompt_text, img_path, description, env):
    """description 必须传入，否则等于评空串。"""
    assert description and description.strip(), 'refuse to judge an empty description'
    body = json.dumps({
        'model': 'judge', 'temperature': 0, 'max_tokens': 12288,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [
            {'role': 'system', 'content': prompt_text},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': '请对这张图片的摘要进行评价'},
                {'type': 'image_url', 'image_url': {
                    'url': 'data:image/jpeg;base64,' + base64.b64encode(img_path.read_bytes()).decode()}},
                {'type': 'text', 'text': description.replace('\n', '').replace('\r', '')}]}]}).encode()
    req = urllib.request.Request(JUDGE_URL, data=body, method='POST',
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1200) as r:
        resp = json.load(r)
    return resp['choices'][0]['message']['content']


def sample_and_rank(stage, max_images, group_size, temperature, run_name):
    """阶段1+2：采样 G 条并用 397B 评分，保存 top-1。"""
    import os, subprocess
    base = json.loads((BASE / 'dev200-baseline-active-v1.json').read_text())
    argv_t = list(base['argv_template'])
    # 采样时必须同时放开 temp / top-p / top-k，否则 top-k=1 会让输出完全确定
    for i, a in enumerate(argv_t):
        if a == '--temp':
            argv_t[i + 1] = str(temperature)
        elif a == '--top-p':
            argv_t[i + 1] = '0.95'
        elif a == '--top-k':
            argv_t[i + 1] = '40'
        elif a == '--min-p':
            argv_t[i + 1] = '0.0'
    # 只取有训练 trace 的图，否则采样的标签无法用于 SFT
    bridge = ROOT / 'experiment_lab/runs/quality-r4/scale256-20261102/bridge-v1'
    have = {d.name for d in bridge.iterdir()
            if d.is_dir() and (d / 'trace' / 'native_ids.i32').exists()}
    allrows = json.loads((BASE / 'native640-stream-plan-v1.json').read_text())['rows']
    rows = [r for r in allrows if str(r['id']) in have][:max_images]
    print(f'[data] {len(rows)} rows with trace (of {len(allrows)})', flush=True)
    out = OUT / run_name
    out.mkdir(parents=True, exist_ok=True)
    cli = str(ROOT / 'runtime/bin/llama-mtmd-cli')
    env_os = dict(os.environ, CUDA_VISIBLE_DEVICES='',
                  LD_LIBRARY_PATH=str(ROOT / 'runtime/bin') + ':' + str(ROOT / 'runtime/native-toolchain/lib'),
                  GGML_BACKEND_DIR=str(ROOT / 'runtime/bin'))
    model = '/tmp/model-384-ssmout4.gguf'
    mm = '/tmp/mmproj_f16b.gguf'
    gen = OUT / f'{run_name}_images'
    gen.mkdir(parents=True, exist_ok=True)
    jenv = load_judge_env()
    judge_prompt = (ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/judge.md').read_text(encoding='utf-8')

    done = 0
    for k, row in enumerate(rows):
        rid = str(row['id'])
        dst = out / rid
        if (dst / 'best.json').exists():
            done += 1
            continue
        src = ROOT / row['input640']['path']
        if not src.exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        img = gen / f'{rid}.png'
        if not img.exists():
            img.write_bytes(src.read_bytes())
        # 采样 G 条
        cands = []
        for g in range(group_size):
            argv = [{'CLI': cli, 'MODEL': model, 'VISION': mm, 'IMAGE': str(img)}.get(a, a) for a in argv_t]
            argv += ['--seed', str(1000 + g)]
            try:
                r = subprocess.run(argv, capture_output=True, text=True, env=env_os,
                                   cwd=ROOT, timeout=900)
                t = r.stdout.strip()
                if 8 <= len(t) <= 250:
                    cands.append(t)
            except Exception:
                pass
        if not cands:
            print(f'[skip] {rid} no candidates', flush=True)
            continue
        # 评分，取最高
        scored = []
        for t in cands:
            try:
                content = judge(judge_prompt, img, t, jenv)
                _, scores = jenv['parse_scores'](content)
                scored.append((float(jenv['total_score'](scores)), t))
            except Exception as e:
                print(f'  judge err {rid}: {repr(e)[:40]}', flush=True)
        if not scored:
            continue
        scored.sort(key=lambda x: -x[0])
        (dst / 'best.json').write_text(json.dumps(
            dict(id=rid, score=scored[0][0], text=scored[0][1],
                 n_cands=len(cands), n_scored=len(scored),
                 all=[[s, t] for s, t in scored]), ensure_ascii=False, indent=1))
        done += 1
        print(f'{done} {rid} best={scored[0][0]:.2f} (n={len(scored)})', flush=True)
        if done >= max_images:
            break
    print(f'REST DONE {done}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-images', type=int, default=64)
    ap.add_argument('--group-size', type=int, default=4)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--run-name', default='rest-g4-t07')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.smoke:
        args.max_images = 2
        args.group_size = 2
    sample_and_rank(1, args.max_images, args.group_size, args.temperature, args.run_name)
