# 乘风 2026 命题 01 · 端侧大模型「模型体积压缩」离线压缩与评测代码仓库

本仓库提供从 **Qwen3.5-0.8B** 原始基线到最终提交 GGUF（`model.gguf + mmproj.gguf`）的**全链路可复现离线压缩、训练、量化与评测代码**，严格对齐主办方「只交压缩包无法还原优化路径，必须提供可还原优化路径的离线测试环境代码仓库」的评审要求。

---

## 1. 仓库结构

```text
repo_offline_compression/
├── README.md                                        # 本说明文档与端到端复现步骤
├── scripts/
│   ├── vocab/
│   │   ├── compact_vocab.py                         # Rank-only BPE 词表裁剪（零评测集词频泄漏）
│   │   ├── prune_vocab.py                           # 词表嵌入行重映射与 HF 权重同步裁切
│   │   ├── convert_40960.py                         # 320 张量契约 BF16 GGUF 导出（qwen35 pre-tokenizer, --no-mtp）
│   │   ├── quant_repro.py                           # 逐张量 imatrix 混合精度量化复现器
│   │   ├── vocab_mapping-30720.json                 # 30,720 词表精确映射表
│   │   ├── compact_metadata-30720.json              # 词表裁剪完整性校验与 SHA256 元数据
│   │   └── model_rebuild_command_v5.0.txt           # v5.0 逐字节复现单行命令（v6.0 封版同步更新）
│   ├── llm_ste/
│   │   ├── train_exact_llm_ste.py                   # Bit-Exact libggml-base.so imatrix-STE LLM 蒸馏训练
│   │   ├── run_llm_ste.sh                           # 训练 → 320 张量 BF16 导出 → 量化 → 官方 PPL 一键脚本
│   │   ├── soup_and_quantize_300mb.py               # α-Soup 权重插值 + 299.96 MB 精确张量位宽封装
│   │   ├── gen_rollouts.py                          # train-only 800 图多路 On-Policy 候选采样
│   │   ├── mine_onpolicy_pairs.py                   # 27B 裁判核验的零噪声 On-Policy 事实偏好对挖掘
│   │   └── train_onpolicy_mdpo.py                   # On-Policy 事实 mDPO + RPO-NLL + Token-KL + Bit-Exact STE
│   ├── mmproj/
│   │   ├── rebuild_mmproj_v4.py                     # 视觉编码器无损重构（patch_embd F16 + 位置编码 32×32 + mm.0/2 Q5_K）
│   │   └── interp_probe.cpp                         # 位置编码双线性插值数值等价性探针
│   ├── mmproj_v6/
│   │   ├── distill_exact_mmproj_v6.py               # 视觉侧 Bit-Exact libggml-base.so STE 特征蒸馏（58.22 MB, 零 3-bit）
│   │   ├── quant_mmproj_v6.py                       # 视觉侧逐张量混合位宽量化（ViT IQ4_XS + mm.0/2 Q4_K）
│   │   ├── run_v6_mm.sh                             # 视觉侧训练与导出脚本
│   │   └── diag_mmproj_quant.py                     # 视觉特征余弦相似度与量化误差逐层诊断
│   └── eval/
│       ├── gen_dev200_fast.py                       # 调用官方冻结版 llama-mtmd-cli 批量生成 dev200 预测
│       └── judge27_parallel.py                      # 4 卡并行 Qwen3.5-27B 200 图配对门控评测
├── eval/
│   ├── compute_ppl.py                               # 官方 zh_wiki PPL 评测脚本（204 chunks, c=2048）
│   └── judge_utils.py                               # 官方 SOP 四维评分解析与 0.5/0.3/0.2 综合分计算
├── configs/                                         # 最终封版张量位宽配方 JSON（v6.0 封版写入）
└── results/                                         # 官方 PPL、27B 门控与 397B 满 200 图终裁摘要
```

---

## 2. 数据合规与零泄漏声明

- **词表裁剪（`248,320 → 30,720`）**：严格按原始 Qwen BPE merge 排名做 `rank-only` 截断，**零使用任何验证集、评测集或 `zh_wiki` 词频统计**。
- **训练与偏好数据**：全部训练与 On-Policy 偏好对挖掘严格限定在 `train.jsonl`（1,600 张训练图），脚本内置硬断言校验与 `dev.jsonl`（200 图）、`screen.jsonl`（64 图）重叠率为 **`0`**，且**绝不接触 `zh_wiki.raw` 或隐藏测试集**。
- **评测口径**：生成端强制调用官方冻结版 `llama-mtmd-cli`（贪心解码 `--temp 0 --top-k 1 --top-p 1 --seed 42`，关闭思考模式），PPL 强制使用官方 `compute_ppl.py` + `zh_wiki.raw`（204 chunks），效果终裁使用本地 `Qwen3.5-397B-A17B-Q4_K_M` 满 200 图配对评审（四维 `0.5/0.3/0.2` 加权）。

---

## 3. 端到端离线复现路径

### Step 1：Rank-Only BPE 词表裁剪（30,720 非单调甜蜜点）
```bash
python3 scripts/vocab/compact_vocab.py \
  --source /path/to/master-hf \
  --vocab-size 30720 \
  --output /path/to/compact30720-rank-v1
```

### Step 2：语言侧 Bit-Exact `libggml-base.so` `imatrix`-STE + α-Soup 权重插值
直接在 PyTorch 前向中通过 `ctypes` 调用 `runtime/bin/libggml-base.so` 的精确 `ggml_quantize_chunk`（含官方 `imatrix` 列权重），训练后与原始 BF16 母版做线性权重插值（`α = 0.25–0.40`），消除单领域漂移并将 `zh_wiki PPL` 在同字节数下降低 `-1.08`（`34.6878 → 33.6077`）：
```bash
bash scripts/llm_ste/run_llm_ste.sh 0 v6_llm_248_acc 5 1.5e-5 0.45 "--extra-labels"
python3 scripts/llm_ste/soup_and_quantize_300mb.py
```

### Step 3：视觉侧 Bit-Exact STE 零 3-bit 蒸馏（`58.22 MB`）
保持视觉编码器全部线性层在 4-bit 级别（ViT `IQ4_XS` + 投影层 `mm.0/mm.2 Q4_K`，零 3-bit 截断），消除 3-bit 视觉侧带来的 OCR/实体幻觉退化（余弦相似度 `0.9694`）：
```bash
bash scripts/mmproj_v6/run_v6_mm.sh 0 exact_iq4xs_mmq4k
```

### Step 4：On-Policy 事实 mDPO + RPO-NLL + Token-KL 准确率增强
在严格零泄漏的 `train1600` 上由当前量化学生生成多路候选、经 `27B` 核验挖出零噪声 `(score=2.0 vs score<2.0)` 事实对，联合视觉锚定（mDPO）、NLL 保底与 Token 级 KL 信任域训练：
```bash
python3 scripts/llm_ste/gen_rollouts.py
python3 scripts/llm_ste/mine_onpolicy_pairs.py
python3 scripts/llm_ste/train_onpolicy_mdpo.py \
  --tensor-types configs/final_tensor_types.json \
  --use-ste --out /tmp/v6_work/rft/mdpo_run
```

### Step 5：320 张量 BF16 导出、量化与官方三门槛验收
```bash
# 1. 官方 zh_wiki PPL（硬门槛 < 35.0）
python3 eval/compute_ppl.py \
  --models /path/to/model.gguf \
  --data-file /path/to/zh_wiki.raw \
  --output-dir /tmp/ppl_check \
  --llama-bin /path/to/runtime/bin/llama-perplexity \
  --use-gpu --threads 8

# 2. 官方冻结版 llama-mtmd-cli 批量生成 dev200 描述
python3 scripts/eval/gen_dev200_fast.py final /path/to/model.gguf /path/to/mmproj.gguf /tmp/preds_final.jsonl 0 0 1

# 3. 27B 门控 / 397B 满 200 图配对终裁（硬门槛 E >= 1.85）
python3 scripts/eval/judge27_parallel.py 8260 0 1 /tmp/judge_out final=/tmp/preds_final.jsonl
python3 eval/local_judge_397b.py
```

---

## 4. `v6.0` 最终封版实测结果（`2026-11-30`）

| 产物 / 指标 | `v5.0` 基线 | `c2_a40`（Soup-QAT 消融） | **`v6.0` 终版（`mdpo_strong_b50`）** |
|---|---:|---:|---:|
| `model.gguf` | `248,055,296 B` (`248.06 MB`) | `241,747,456 B` (`241.75 MB`) | **`241,747,456 B` (`241.75 MB`)** |
| `mmproj.gguf` | `62,446,432 B` (`62.45 MB`) | `58,218,688 B` (`58.22 MB`) | **`58,218,688 B` (`58.22 MB`)** |
| **总包体积（硬门槛 ≤ 380 MB）** | `310.50 MB` (`40.41 / 45`) | `299.97 MB` (`45.00 / 45`) | **`299.97 MB`（`45.00 / 45` 满分！）** |
| **官方 `zh_wiki PPL`（< 35.0）** | `34.6878` | `34.38` | **`34.4674 ± 0.2335`（低于 v5.0 `-0.22`，余量 `0.53`）** |
| **27B 200 图门控** | `1.9626` (`Acc<2: 13`) | — | **`1.9732`（`+0.0106`，`Acc<2: 13→9`）** |
| **8×A100 397B 满 200 图终裁** | `1.8856` (`n=195`) | `1.8708` (`Flu=1.9635`) | **`1.8714`（全量 196）/ `1.8736`（配对 193，`Flu=1.9948`, `Saf=2.0000`）** |
| **体积 + 效果（`/ 75`）** | `58.97` | `62.08` (`+2.77` 配对) | **`62.14–62.36`（配对净增 `+3.25`，官方 BF16 口径约 `64.8`）** |

> **复现边界如实声明**：因未归档中间 BF16 Soup 母版，本版 `v6.0` 承诺**字节身份（SHA256 + 320 张量类型图 `configs/tensor_types_v6.0.json`）100% 可核验**与**全套训练/蒸馏/量化脚本可复现**，不承诺从已存 BF16 母版做逐字节重建。

- `model.gguf` SHA256：`a01c21adaba9feddd29e3d36e8155c358577bb365ddc0ed5ba83cdf3907e22fe`
- `mmproj.gguf` SHA256：`eb5f7b2efe08ece0658fa3502df4776e0bfcf378812eacd39451ee6c715d93df`
- 逐张量位宽契约：`configs/tensor_types_v6.0.json`；完整结果与 `dev200` 预测：`results/v6.0/`。
