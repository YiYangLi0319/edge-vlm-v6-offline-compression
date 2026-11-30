import base64, json, sys, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path('/path/to/project')
sys.path.insert(0, str(ROOT))
from experiment_lab.r6.rest_self_distill_v1 import load_judge_env

env = load_judge_env()
parse_scores = env["parse_scores"]
total_score = env["total_score"]
PROMPT = (ROOT / 'experiment_lab/runs/quality-r4/official-eval640-20261111-v1/kit/data/prompts/judge.md').read_text(encoding='utf-8')

rows = [json.loads(l) for l in open("/tmp/v6_work/rft/v50_rollouts800.jsonl") if l.strip()]
ports = [8354, 8355, 8356, 8357]

def judge(port, b64, text):
    user_text = f"{PROMPT}\n\n待评测描述：\n{text}"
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
    raw = data["choices"][0]["message"]["content"]
    _, sc = parse_scores(raw)
    return float(total_score(sc)), sc

def worker(s):
    port = ports[s]
    mine = [r for i, r in enumerate(rows) if i % 4 == s]
    out_p = Path(f"/tmp/v6_work/rft/judge27/mined_s{s}.jsonl")
    t0 = time.monotonic()
    n_pairs = 0
    n_greedy_bad = 0
    with out_p.open("w") as fh:
        for k, r in enumerate(mine, 1):
            b64 = base64.b64encode(Path(r["image640"]).read_bytes()).decode("ascii")
            try:
                g_tot, g_sc = judge(port, b64, r["greedy"])
            except Exception as e:
                continue
            scored = [{"src": "greedy", "text": r["greedy"], "score": g_tot, "scores": g_sc}]
            if g_tot < 2.0:
                n_greedy_bad += 1
                # Score teacher + up to 2 unique samples to find a verified 2.0 chosen!
                cands = [("teacher", r["teacher"])]
                for idx, stxt in enumerate(r["samples"][:2]):
                    if stxt and stxt != r["greedy"]:
                        cands.append((f"sample{idx}", stxt))
                for src, txt in cands:
                    try:
                        st, ssc = judge(port, b64, txt)
                        scored.append({"src": src, "text": txt, "score": st, "scores": ssc})
                    except Exception:
                        pass
            elif k <= 60:
                # For first 60 perfect-greedy images per shard (240 total), check 1 sample for on-policy hard negatives
                for idx, stxt in enumerate(r["samples"][:1]):
                    if stxt and stxt != r["greedy"]:
                        try:
                            st, ssc = judge(port, b64, stxt)
                            scored.append({"src": f"sample{idx}", "text": stxt, "score": st, "scores": ssc})
                        except Exception:
                            pass
            rec = {"id": r["id"], "image640": r["image640"], "teacher": r["teacher"], "greedy_score": g_tot, "scored": scored}
            hi = [x for x in scored if x["score"] >= 2.0]
            lo = [x for x in scored if x["score"] < 2.0]
            if hi and lo:
                n_pairs += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if k % 25 == 0 or k == len(mine):
                print(f"[miner s{s}/p{port}] {k}/{len(mine)} ({time.monotonic()-t0:.0f}s) greedy_bad={n_greedy_bad} pairs_imgs={n_pairs}", flush=True)

with ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(worker, range(4)))

# Aggregate clean verified pairs + verified 2.0 positives!
all_recs = []
for s in range(4):
    for l in open(f"/tmp/v6_work/rft/judge27/mined_s{s}.jsonl"):
        if l.strip(): all_recs.append(json.loads(l))

pairs = []
positives = []
for r in all_recs:
    scored = r["scored"]
    # Best positive: prefer on-policy 2.0 student rollout (greedy/sample) to avoid style shift; else 2.0 teacher!
    onpol_2 = [x for x in scored if x["score"] >= 2.0 and x["src"] != "teacher"]
    teach_2 = [x for x in scored if x["score"] >= 2.0 and x["src"] == "teacher"]
    bads = [x for x in scored if x["score"] < 2.0]
    best_pos = onpol_2[0] if onpol_2 else (teach_2[0] if teach_2 else None)
    if best_pos:
        positives.append({"id": r["id"], "image640": r["image640"], "caption": best_pos["text"], "src": best_pos["src"]})
    if best_pos and bads:
        # Sort bads worst-first; emit up to 2 pairs per image
        bads.sort(key=lambda x: x["score"])
        for b in bads[:2]:
            if b["text"] != best_pos["text"]:
                pairs.append({
                    "id": r["id"], "image640": r["image640"],
                    "chosen": best_pos["text"], "chosen_src": best_pos["src"], "chosen_score": best_pos["score"],
                    "rejected": b["text"], "rejected_src": b["src"], "rejected_score": b["score"],
                })

with open("/tmp/v6_work/rft/verified_dpo_pairs.jsonl", "w") as fh:
    for p in pairs: fh.write(json.dumps(p, ensure_ascii=False) + "\n")
with open("/tmp/v6_work/rft/verified_pos2.jsonl", "w") as fh:
    for p in positives: fh.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"MINING COMPLETE: total_imgs={len(all_recs)} verified_pos2={len(positives)} verified_dpo_pairs={len(pairs)}", flush=True)
