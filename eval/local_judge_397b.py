"""Server-side 397B local-judge sweeper: fills the 54 pairs missing after the
cloud quotas died. Uses the on-host llama-server at 127.0.0.1:8397 with the
organizer's judge.md prompt and three-part message. Greedy, no thinking.
Writes one score.json per task dir, same schema as the cloud runs.
"""
import base64, json, pathlib, sys, time, urllib.request

ROOT = pathlib.Path('/path/to/project')
EVAL = ROOT / 'experiment_lab/runs/quality-r4/judge397-local-20261119-v1'
KIT_EVAL = ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/eval.py'
PROMPT = ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/judge.md'
DIRS = {
    'b': ROOT / 'experiment_lab/runs/quality-r4/factual-labels1600-20261116-v1/final400-dev-pipeline-recovery-v1/B/dev200',
    'base': ROOT / 'experiment_lab/runs/quality-r4/factual-labels1600-20261116-v1/dev200-baseline-native640-v1',
}
URL = 'http://127.0.0.1:8397/v1/chat/completions'

import ast, hashlib, re
names = {'digest', 'clean', 'unique_json_fields', 'repair_json_quotes', 'parse_scores',
         'total_score', 'scoring_spec', 'fingerprint'}
tree = ast.parse(KIT_EVAL.read_text())
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
env = {'json': json, 'hashlib': hashlib, 're': re,
       'DIMENSIONS': ('Safety', 'Fluency', 'Integrity', 'Accuracy')}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(KIT_EVAL), 'exec'), env)


def payload(desc, img_path):
    data = pathlib.Path(img_path).read_bytes()
    return {
        'model': 'judge',
        'messages': [
            {'role': 'system', 'content': PROMPT.read_text(encoding='utf-8')},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': '请对这张图片的摘要进行评价'},
                {'type': 'image_url',
                 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(data).decode()}},
                {'type': 'text', 'text': desc.replace('\n', '').replace('\r', '')},
            ]},
        ],
        'temperature': 0,
        'max_tokens': 12288,
        'chat_template_kwargs': {'enable_thinking': False},
    }


def main():
    plan = json.loads((EVAL / 'missing54.json').read_text())
    log = (EVAL / 'sweep.log').open('a')
    for arm in ('base', 'b'):
        out = EVAL / arm
        out.mkdir(exist_ok=True)
        ids = plan[arm]
        print(f'=== {arm}: {len(ids)} pending ===', flush=True)
        for i in ids:
            folder = out / i
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'score.json').exists():
                continue
            pred = json.loads((DIRS[arm] / i / 'prediction.json').read_text())
            img = pred['source_image']['path']
            body = json.dumps(payload(pred['text'], img)).encode()
            req = urllib.request.Request(URL, data=body, method='POST',
                                         headers={'Content-Type': 'application/json'})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=1200) as r:
                    resp = json.load(r)
            except Exception as exc:
                (folder / 'error.json').write_text(json.dumps(
                    {'error': repr(exc)[:200], 't': time.time()}))
                print(f'{arm} {i} ERR {exc}', flush=True)
                continue
            content = resp['choices'][0]['message']['content']
            try:
                parsed, scores = env['parse_scores'](content)
                total = env['total_score'](scores)
            except Exception:
                (folder / 'unparsed.json').write_text(json.dumps(
                    {'content': content[:4000]}, ensure_ascii=False))
                print(f'{arm} {i} UNPARSED', flush=True)
                continue
            (folder / 'score.json').write_text(json.dumps(
                dict(id=i, arm=arm, scores=dict(scores), score=float(total),
                     usage=resp.get('usage'), local_judge=True,
                     seconds=round(time.time() - t0, 1)),
                ensure_ascii=False, indent=1))
            print(f'{arm} {i} score={total:.2f} {time.time()-t0:.0f}s', flush=True)
    print('SWEEP DONE', flush=True)


if __name__ == '__main__':
    main()
