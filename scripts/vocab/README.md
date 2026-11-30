# v5.0 语言模型词表裁剪与手术级量化复现说明

1. **零训练 rank-only 词表裁剪（57,344 → 30,720）**：
   - 使用 `compact_vocab.py` / `prune_vocab.py`，仅按原始 Qwen BPE merge 排名做前缀闭包（`frequencies={}`，零使用 `zh_wiki` 或 `dev200` 词频），生成 30,720 词表 HF 权重与 `compact_metadata-30720.json`、`vocab_mapping-30720.json`。
2. **锁定版 HF → BF16 GGUF 导出（320 张量）**：
   - 使用锁定版 `llama-converter`（`--outtype bf16 --no-mtp`，`qwen35` pre-tokenizer，保持 `ssm_alpha`/`ssm_beta`/`attn_qkv`/`attn_gate` 拆分结构与冻结版 `runtime/bin/llama-mtmd-cli` 100% 兼容）。
3. **手术级纯 `Q3_K` 量化（320 张量显式 pin，零 `IQ4_XS`）**：
   - 绑定同一 `imatrix-out.gguf`（sha256 `d819c9ef...1603`）与官方 `llama-quantize`（sha256 `d8b20885...5b6f`），执行 `model_rebuild_command_v5.0.txt` 中的单行命令（在 v4.0 320 张量契约基础上仅将 5 个 `ffn_up Q4_K`、3 个 `attn_gate Q4_K` 降至 `Q3_K`，`blk.0.ssm_out Q5_K` 降至 `Q4_K`）。
   - 输出 `model.gguf`：`248,055,296 B`（`248.06 MB`），sha256 `9c87cfc02752cc9e8842d629d14fb83a5179e90933d9d09f0a1564b80f5897a6`。
