import base64, json, math, os, sys, time, urllib.request
from pathlib import Path

ROOT = Path('/path/to/project')
sys.path.insert(0, str(ROOT))
from experiment_lab.r6.rest_self_distill_v1 import load_judge_env

env = load_judge_env()
parse_scores = env["parse_scores"]
total_score = env["total_score"]
PROMPT = (ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/judge.md').read_text(encoding='utf-8')
DEV640 = ROOT / 'artifacts/vocab384-master-20261118-v1/dev640'

def call_server(port, img_path, pred_text):
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode('ascii')
    user_text = f"{PROMPT}\n\n待评测描述：\n{pred_text}"
    payload = {
        "model": "qwen3.5-27b",
        "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": user_text},
            ]}
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode('utf-8'),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return data["choices"][0]["message"]["content"]

def main():
    port = int(sys.argv[1])
    shard_idx = int(sys.argv[2])
    num_shards = int(sys.argv[3])
    out_dir = Path(sys.argv[4])
    arm_files = sys.argv[5:]  # format arm=jsonl_path

    arm_preds = {}
    for spec in arm_files:
        arm, path = spec.split("=", 1)
        d = {}
        for line in Path(path).read_text().splitlines():
            if not line.strip(): continue
            r = json.loads(line)
            if r.get("arm") == arm or len(set()) == 0:
                if "arm" in r and r["arm"] != arm:
                    continue
                d[str(r["image_id"])] = r["prediction"]
        arm_preds[arm] = d

    common_ids = sorted(set.intersection(*(set(d.keys()) for d in arm_preds.values())), key=lambda x: int(x))
    my_ids = [rid for i, rid in enumerate(common_ids) if i % num_shards == shard_idx]
    print(f"[shard {shard_idx} port {port}] {len(my_ids)}/{len(common_ids)} ids, arms={list(arm_preds.keys())}", flush=True)

    t0 = time.monotonic()
    n_done = 0
    for k, rid in enumerate(my_ids, 1):
        img = DEV640 / rid / 'input640.png'
        for arm in arm_preds:
            sd = out_dir / arm / rid
            sf = sd / 'score.json'
            if sf.exists():
                continue
            pred = arm_preds[arm][rid]
            t = time.monotonic()
            try:
                raw = call_server(port, img, pred)
                _, sc_dict = parse_scores(raw)
                tot = float(total_score(sc_dict))
                sd.mkdir(parents=True, exist_ok=True)
                sf.write_text(json.dumps({"id": rid, "arm": arm, "scores": sc_dict, "score": tot, "raw": raw}, ensure_ascii=False))
                n_done += 1
                if n_done % 15 == 0:
                    print(f"[s{shard_idx}] {k}/{len(my_ids)} {rid} {arm}={tot:.2f} ({time.monotonic()-t:.1f}s, avg={(time.monotonic()-t0)/n_done:.1f}s)", flush=True)
            except Exception as e:
                print(f"[s{shard_idx}] ERR {rid} {arm}: {e!r}", flush=True)
    print(f"[shard {shard_idx}] FINISHED {n_done} calls in {time.monotonic()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
