import base64, json, random, sys, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("/path/to/project")
SYS_PROMPT = (ROOT / "experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/infer_system_prompt.md").read_text(encoding="utf-8")
dev_ids = {str(json.loads(l)["id"]) for l in open(ROOT / "experiment_lab/data/dev.jsonl") if l.strip()}
scr_ids = {str(json.loads(l)["id"]) for l in open(ROOT / "experiment_lab/data/screen.jsonl") if l.strip()}

rows = [json.loads(l) for l in open("/tmp/v5_work/mmproj_train/train1600_640.jsonl") if l.strip()]
rows = [r for r in rows if str(r["id"]) not in dev_ids and str(r["id"]) not in scr_ids]
assert len(rows) == 1600, f"Unexpected train rows: {len(rows)}"

# Deterministic shuffle, take first 800 strictly train-only rows
rng = random.Random(20261130)
rng.shuffle(rows)
selected = rows[:800]

ports = [8314, 8315, 8316, 8317]

def query(port, b64_img, temp, seed):
    payload = {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                {"type": "text", "text": "描述图片内容。"},
            ]},
        ],
        "max_tokens": 128,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.9,
        "top_k": 1 if temp == 0.0 else 40,
        "repeat_penalty": 1.0,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    txt = d["choices"][0]["message"]["content"]
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1]
    return txt.strip().replace("\n", " ")

def worker(shard_idx):
    port = ports[shard_idx]
    mine = [r for i, r in enumerate(selected) if i % 4 == shard_idx]
    out_p = Path(f"/tmp/v6_work/rft/rollouts_s{shard_idx}.jsonl")
    t0 = time.monotonic()
    with out_p.open("w") as fh:
        for k, r in enumerate(mine, 1):
            b64 = base64.b64encode(Path(r["image640"]).read_bytes()).decode("ascii")
            cands = []
            # 1 greedy + 3 diverse sampled (T=0.7)
            for temp, seed in [(0.0, 42), (0.7, 101), (0.7, 202), (0.7, 303)]:
                cands.append(query(port, b64, temp, seed))
            uniq_cands = []
            for c in cands:
                if c and c not in uniq_cands:
                    uniq_cands.append(c)
            rec = {
                "id": str(r["id"]),
                "image640": r["image640"],
                "teacher": r["caption"],
                "greedy": cands[0],
                "samples": cands[1:],
                "unique": uniq_cands,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if k % 40 == 0 or k == len(mine):
                print(f"[rollout s{shard_idx}/p{port}] {k}/{len(mine)} ({time.monotonic()-t0:.0f}s) uniq_sample={len(uniq_cands)} greedy={cands[0][:40]}", flush=True)

with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(worker, range(4)))

# Merge shards
merged = []
for s in range(4):
    for l in open(f"/tmp/v6_work/rft/rollouts_s{s}.jsonl"):
        if l.strip(): merged.append(json.loads(l))
merged.sort(key=lambda x: int(x["id"]))
with open("/tmp/v6_work/rft/v50_rollouts800.jsonl", "w") as fh:
    for r in merged:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"MERGED {len(merged)} rollouts to /tmp/v6_work/rft/v50_rollouts800.jsonl", flush=True)
