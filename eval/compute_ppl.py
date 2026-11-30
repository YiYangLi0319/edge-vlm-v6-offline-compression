
#!/usr/bin/env python3
"""
Perplexity（困惑度）批量计算脚本
================================
调用 llama.cpp 的 llama-perplexity 工具，对多个 GGUF 模型计算 token-level 困惑度，
输出详细结果和汇总统计到 results/ppl/ 目录。

使用方法:
    python compute_ppl.py
    python compute_ppl.py --models-dir models/baseline
    python compute_ppl.py --models Qwen3.5-0.8B-F16.gguf --models Qwen3.5-0.8B-Q4_K_M.gguf
    python compute_ppl.py --data-file data/wikipedia/en.raw --data-file data/wikipedia/zh.raw
    python compute_ppl.py --ctx-size 2048 --chunks 50
    python compute_ppl.py --threads 4 --use-gpu
    python compute_ppl.py --llama-bin /path/to/llama-perplexity

输出:
    results/ppl/ppl_summary.csv   # 每个模型的汇总统计
    results/ppl/ppl_detail.csv    # 每个 chunk 的逐条 PPL
"""

import os
import re
import sys
import csv
import time
import argparse
import logging
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple, Optional

# ============================================================================
# 配置
# ============================================================================

SCRIPT_DIR = Path(__file__).parent.resolve()
ROOT_DIR = SCRIPT_DIR.parent

# 默认 llama-perplexity 路径，可被 --llama-bin 参数或 LLAMA_PERPLEXITY 环境变量覆盖
DEFAULT_LLAMA_BIN = ROOT_DIR / "llama.cpp" / "build" / "bin" / "llama-perplexity"

DEFAULT_MODEL_DIRS = [
    ROOT_DIR / "models" / "baseline",
    ROOT_DIR / "models" / "pruned",
    ROOT_DIR / "models" / "finetuned",
]
DEFAULT_DATA_FILES = [
    ROOT_DIR / "data" / "wikipedia" / "en.raw",
    ROOT_DIR / "data" / "wikipedia" / "zh.raw",
]
DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "ppl"

DEFAULT_CTX_SIZE = 2048
DEFAULT_BATCH_SIZE = 512
DEFAULT_THREADS = 8
DEFAULT_CHUNKS = -1  # -1 = all chunks

# ============================================================================
# 日志
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================================
# 辅助函数
# ============================================================================

def find_model_files(models_dirs: List[str]) -> List[Path]:
    """扫描多个 models 子目录，返回所有 GGUF 模型文件（排除 mmproj-*.gguf）。"""
    models = []
    for d in models_dirs:
        d = Path(d)
        if not d.is_dir():
            logger.warning(f"  跳过不存在的模型目录: {d}")
            continue
        for p in sorted(d.glob("*.gguf")):
            # 排除 mmproj-*.gguf（例如 mmproj-F16.gguf, mmproj-Q8_0.gguf）
            if p.name.startswith("mmproj"):
                continue
            models.append(p)
    return models


def model_display_name(model_path: Path) -> str:
    """从模型文件路径提取展示名称（父目录 + 量化后缀）。

    例如: models/baseline/Qwen3.5-0.8B-Q4_K_M.gguf → baseline/Q4_K_M
          models/baseline/Qwen3.5-0.8B-Q3_K_S-Pruned.gguf → baseline/Q3_K_S-Pruned
          models/pruned/Qwen3.5-0.8B-Q3_K_S-Pruned.gguf → pruned/Q3_K_S-Pruned
          models/finetuned/Qwen3.5-0.8B-F16.gguf → finetuned/F16
    """
    parent = model_path.parent.name  # baseline / pruned / finetuned
    stem = model_path.stem  # 去掉 .gguf
    # 量化后缀列表
    quant_suffixes = ["F16", "F32", "Q8_0", "Q4_K_M", "Q3_K_S",
                      "Q2_K", "Q5_K_M", "Q5_K_S", "Q6_K", "IQ4_NL", "IQ3_XXS"]
    # 处理 -Pruned 后缀：先剥离，识别量化后缀后再拼回
    pruned_tag = ""
    if stem.endswith("-Pruned"):
        stem = stem[:-len("-Pruned")]
        pruned_tag = "-Pruned"
    for suffix in quant_suffixes:
        if stem.endswith(suffix):
            return f"{parent}/{suffix}{pruned_tag}"
    return f"{parent}/{stem}{pruned_tag}"


def parse_perplexity_output(stdout: str) -> Tuple[Optional[float], Optional[float], List[Dict]]:
    """解析 llama-perplexity 的标准输出，提取 PPL 统计。

    llama-perplexity --ppl-output-type 1 的输出格式:
          0  16.3532  2.794425  0.180485
        512  18.7844  2.933025  0.130152
       1024  18.6575  2.926248  0.112982
    Final estimate: PPL = 18.6575 +/- 2.10796

    Returns:
        (ppl_mean, ppl_stddev, chunks) 或 (None, None, []) 若解析失败
    """
    chunks = []

    # 解析每个 chunk 行：token_offset  ppl  log_ppl  stddev
    # 格式: 空白 + 数字 + 空格 + 数字 + 空格 + 数字 + 空格 + 数字
    chunk_pattern = re.compile(
        r'^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$'
    )
    for line in stdout.splitlines():
        m = chunk_pattern.match(line)
        if m:
            chunks.append({
                "token_offset": int(m.group(1)),
                "ppl": float(m.group(2)),
                "log_ppl": float(m.group(3)),
                "stddev": float(m.group(4)),
            })

    # 解析最终行：Final estimate: PPL = 18.6575 +/- 2.10796
    final_pattern = re.compile(r'Final estimate: PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)')
    m = final_pattern.search(stdout)
    if m:
        ppl_mean = float(m.group(1))
        ppl_stddev = float(m.group(2))
    else:
        # fallback: 从 chunks 自行计算
        if chunks:
            ppl_vals = [c["ppl"] for c in chunks]
            ppl_mean = sum(ppl_vals) / len(ppl_vals)
            ppl_stddev = 0.0
        else:
            ppl_mean = None
            ppl_stddev = None

    return ppl_mean, ppl_stddev, chunks


# ============================================================================
# 核心：运行 llama-perplexity
# ============================================================================

def run_perplexity(
    model_path: Path,
    data_file: Path,
    llama_bin: Path = DEFAULT_LLAMA_BIN,
    ctx_size: int = DEFAULT_CTX_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threads: int = DEFAULT_THREADS,
    chunks: int = DEFAULT_CHUNKS,
    use_gpu: bool = False,
    timeout: int = 600,
) -> Tuple[Optional[float], Optional[float], float, List[Dict], str, str]:
    """
    对指定模型运行 llama-perplexity。

    Args:
        model_path: GGUF 模型路径
        data_file: 测试语料文本文件
        llama_bin: llama-perplexity 可执行文件路径
        ctx_size: 上下文大小
        batch_size: 批大小
        threads: CPU 线程数
        chunks: 最大 chunk 数 (-1 = all)
        use_gpu: 是否使用 GPU 加速
        timeout: 超时秒数

    Returns:
        (ppl_mean, ppl_stddev, elapsed_sec, chunks, stdout, stderr)
    """
    cmd = [
        str(llama_bin),
        "-m", str(model_path),
        "-f", str(data_file),
        "-t", str(threads),
        "-c", str(ctx_size),
        "-b", str(batch_size),
        "--ppl-output-type", "1",      # 输出含每个 chunk 的详细 PPL
        "--chunks", str(chunks),
        "--no-warmup",                  # 跳过预热，加快速度
    ]

    if use_gpu:
        cmd += ["-ngl", "99"]
    else:
        cmd += ["-ngl", "0"]

    logger.debug(f"  命令: {' '.join(cmd)}")

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.time() - t0
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        return None, None, elapsed, [], "", f"TIMEOUT after {timeout}s"
    except Exception as e:
        elapsed = time.time() - t0
        return None, None, elapsed, [], "", str(e)

    stdout = result.stdout
    stderr = result.stderr

    if result.returncode != 0:
        err_snippet = (stderr or stdout)[-500:].strip().replace("\n", " | ")
        return None, None, elapsed, [], stdout, f"EXIT {result.returncode}: {err_snippet}"

    # llama-perplexity 的 chunk 数据在 stdout，Final estimate 在 stderr
    ppl_mean, ppl_stddev, chunk_list = parse_perplexity_output(stdout + "\n" + stderr)

    if ppl_mean is None:
        return None, None, elapsed, chunk_list, stdout, "PARSE_ERROR: could not find Final estimate"

    return ppl_mean, ppl_stddev, elapsed, chunk_list, stdout, stderr


# ============================================================================
# 主流程
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PPL 困惑度批量计算 —— 基于 llama.cpp llama-perplexity",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python compute_ppl.py
  python compute_ppl.py --models-dir models/baseline --models-dir models/pruned
  python compute_ppl.py --models Qwen3.5-0.8B-F16.gguf --models Qwen3.5-0.8B-Q4_K_M.gguf
  python compute_ppl.py --data-file data/wikipedia.en/train-00000-of-00041.raw
  python compute_ppl.py --ctx-size 2048 --chunks 50
  python compute_ppl.py --threads 4 --use-gpu
  python compute_ppl.py --llama-bin /path/to/llama-perplexity
        """,
    )
    parser.add_argument(
        "--models-dir",
        action="append",
        default=[],
        help=(
            "模型目录路径（可多次指定，默认扫描 models/baseline、models/pruned、"
            "models/finetuned）"
        ),
    )
    parser.add_argument(
        "--models",
        action="append",
        default=[],
        help="指定模型 .gguf 文件路径（可多次使用；若提供则忽略 --models-dir）",
    )
    parser.add_argument(
        "--data-file",
        action="append",
        default=[],
        help=(
            "测试语料文件路径（可多次指定；默认使用 data/wikipedia/en.raw 和 "
            "data/wikipedia/zh.raw）"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"输出目录（默认: {DEFAULT_OUTPUT_DIR}）",
    )
    parser.add_argument(
        "--llama-bin",
        default=None,
        help=(
            "llama-perplexity 可执行文件路径（默认: {bin}）。"
            "也可通过 LLAMA_PERPLEXITY 环境变量指定。"
        ).format(bin=DEFAULT_LLAMA_BIN),
    )
    parser.add_argument(
        "--ctx-size", "-c",
        type=int,
        default=DEFAULT_CTX_SIZE,
        help=f"上下文大小（默认: {DEFAULT_CTX_SIZE}）",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"批大小（默认: {DEFAULT_BATCH_SIZE}）",
    )
    parser.add_argument(
        "--threads", "-t",
        type=int,
        default=DEFAULT_THREADS,
        help=f"CPU 线程数（默认: {DEFAULT_THREADS}）",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=DEFAULT_CHUNKS,
        help=f"最大 chunk 数，-1=全部（默认: {DEFAULT_CHUNKS}）",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        default=False,
        help="启用 GPU 加速（-ngl 99，所有层 offload）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="单个模型超时秒数（默认: 600）",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="输出 llama-perplexity 的完整 stdout/stderr",
    )

    args = parser.parse_args()

    # ---- 0) 解析 llama-perplexity 路径 ----
    # 优先级: --llama-bin 参数 > LLAMA_PERPLEXITY 环境变量 > 默认路径
    llama_bin = Path(args.llama_bin) if args.llama_bin else (
        Path(os.environ["LLAMA_PERPLEXITY"]) if os.environ.get("LLAMA_PERPLEXITY") else DEFAULT_LLAMA_BIN
    )

    if not llama_bin.exists():
        logger.error(f"llama-perplexity 不存在: {llama_bin}")
        logger.error(f"请通过 --llama-bin 参数或 LLAMA_PERPLEXITY 环境变量指定正确路径")
        sys.exit(1)
    logger.info(f"使用 llama-perplexity: {llama_bin}")

    # ---- 1) 验证输入 ----
    data_files = []
    if args.data_file:
        for f in args.data_file:
            p = Path(f)
            if not p.is_absolute():
                p = ROOT_DIR / f
            data_files.append(p)
    else:
        data_files = list(DEFAULT_DATA_FILES)

    for df in data_files:
        if not df.exists():
            logger.error(f"测试语料文件不存在: {df}")
            sys.exit(1)

    lang_names = [df.stem for df in data_files]  # en, zh, ...
    logger.info(f"测试语料 ({len(data_files)} 个): {', '.join(str(df) for df in data_files)}")

    # 收集模型文件
    if args.models:
        # 用户显示指定模型路径，直接使用
        model_files = []
        for m in args.models:
            p = Path(m)
            if not p.is_absolute():
                # 相对路径：依次在 baseline/pruned/finetuned 中查找
                found = False
                for d in DEFAULT_MODEL_DIRS:
                    candidate = d / m
                    if candidate.exists():
                        model_files.append(candidate)
                        found = True
                        break
                if not found:
                    # 尝试 ROOT_DIR / "models" 根目录
                    candidate = ROOT_DIR / "models" / m
                    if candidate.exists():
                        model_files.append(candidate)
                    else:
                        logger.warning(f"  未找到模型文件: {m}（已搜索默认模型目录）")
            else:
                model_files.append(p)
    else:
        # 默认：扫描 baseline、pruned、finetuned 三个目录
        if args.models_dir:
            models_dirs = args.models_dir
        else:
            models_dirs = [str(d) for d in DEFAULT_MODEL_DIRS]
        model_files = find_model_files(models_dirs)

    if not model_files:
        logger.error(f"未找到 GGUF 模型文件。请检查 --models-dir 或 --models 参数。\n"
               f"默认扫描目录: {[str(d) for d in DEFAULT_MODEL_DIRS]}")
        sys.exit(1)

    # 过滤不存在文件并去重
    valid_models = []
    seen = set()
    for m in model_files:
        if not m.exists():
            logger.warning(f"  跳过不存在的模型: {m}")
            continue
        if m.name in seen:
            continue
        seen.add(m.name)
        valid_models.append(m)

    if not valid_models:
        logger.error("没有有效的模型文件。")
        sys.exit(1)

    logger.info(f"找到 {len(valid_models)} 个模型文件:")
    for m in valid_models:
        logger.info(f"  - {m.name}")

    # ---- 2) 创建输出目录 ----
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 3) 逐模型计算 ----
    all_summaries: List[Dict] = []
    all_details: List[Dict] = []

    total_start = time.time()

    for model_path in valid_models:
        name = model_display_name(model_path)

        for data_file, lang in zip(data_files, lang_names):
            logger.info(f"\n{'='*60}")
            logger.info(f"  计算 PPL: {name}  [{lang}]  ({model_path.name})")
            logger.info(f"{'='*60}")

            ppl_mean, ppl_stddev, elapsed, chunks, stdout, stderr = run_perplexity(
                model_path=model_path,
                data_file=data_file,
                llama_bin=llama_bin,
                ctx_size=args.ctx_size,
                batch_size=args.batch_size,
                threads=args.threads,
                chunks=args.chunks,
                use_gpu=args.use_gpu,
                timeout=args.timeout,
            )

            # 输出详细日志
            if args.verbose:
                if stdout.strip():
                    logger.info(f"  --- STDOUT ---\n{stdout.strip()}\n  --- END ---")
                if stderr.strip():
                    logger.info(f"  --- STDERR ---\n{stderr.strip()}\n  --- END ---")

            if ppl_mean is None:
                logger.error(f"  {name} [{lang}]: 计算失败 — {stderr[:200] if stderr else 'unknown error'}")
                all_summaries.append({
                    "model": name,
                    "model_file": model_path.name,
                    "lang": lang,
                    "ppl": "",
                    "ppl_stddev": "",
                    "chunks_processed": len(chunks),
                    "context_size": args.ctx_size,
                    "compute_time_sec": round(elapsed, 2),
                    "status": "error",
                    "error_msg": stderr[:500] if stderr else "",
                })
                continue

            # 统计
            logger.info(f"  {name} [{lang}]: PPL = {ppl_mean:.4f} ± {ppl_stddev:.4f}  "
                         f"(chunks={len(chunks)}, time={elapsed:.1f}s)")

            all_summaries.append({
                "model": name,
                "model_file": model_path.name,
                "lang": lang,
                "ppl": round(ppl_mean, 4),
                "ppl_stddev": round(ppl_stddev, 4),
                "chunks_processed": len(chunks),
                "context_size": args.ctx_size,
                "compute_time_sec": round(elapsed, 2),
                "status": "ok",
                "error_msg": "",
            })

            # 存 detail 行
            for c in chunks:
                all_details.append({
                    "model": name,
                    "model_file": model_path.name,
                    "lang": lang,
                    "token_offset": c["token_offset"],
                    "chunk_ppl": round(c["ppl"], 4),
                    "chunk_log_ppl": round(c["log_ppl"], 4),
                    "chunk_stddev": round(c["stddev"], 4),
                })

    total_elapsed = time.time() - total_start

    if not all_summaries:
        logger.error("没有成功计算任何模型的 PPL。")
        sys.exit(1)

    # ---- 4) 写出结果 ----

    # 4a) 汇总 CSV
    summary_path = os.path.join(args.output_dir, "ppl_summary.csv")
    summary_fields = [
        "model", "model_file", "lang", "ppl", "ppl_stddev",
        "chunks_processed", "context_size", "compute_time_sec",
        "status", "error_msg",
    ]
    with open(summary_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(all_summaries)
    logger.info(f"\n汇总结果已保存: {summary_path}")

    # 4b) 详细结果 CSV（如果有 chunk 级别数据）
    if all_details:
        detail_path = os.path.join(args.output_dir, "ppl_detail.csv")
        detail_fields = [
            "model", "model_file", "lang", "token_offset",
            "chunk_ppl", "chunk_log_ppl", "chunk_stddev",
        ]
        with open(detail_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=detail_fields)
            writer.writeheader()
            writer.writerows(all_details)
        logger.info(f"详细结果已保存: {detail_path}")

    # ---- 5) 打印汇总报告 ----
    print("\n" + "=" * 75)
    print("Perplexity 计算结果汇总")
    print("=" * 75)
    print(f"测试语料:     {', '.join(lang_names)}")
    print(f"上下文大小:   {args.ctx_size}")
    print(f"GPU 加速:     {'ON' if args.use_gpu else 'OFF'}")
    print(f"总耗时:       {total_elapsed:.1f}s ({total_elapsed / 60:.1f}min)")

    # 按语言分组输出
    for lang in lang_names:
        lang_summaries = [s for s in all_summaries if s["lang"] == lang]
        ok_list = [s for s in lang_summaries if s["status"] == "ok"]
        err_list = [s for s in lang_summaries if s["status"] != "ok"]
        ok_list.sort(key=lambda x: x["ppl"] if isinstance(x["ppl"], (int, float)) else float("inf"))

        print(f"\n  [{lang}]")
        print("  " + "-" * 70)
        for s in ok_list:
            print(f"  {s['model']:<25s}  PPL={s['ppl']:.4f} ± {s['ppl_stddev']:.4f}  "
                  f"(chunks={s['chunks_processed']}, {s['compute_time_sec']:.1f}s)")
        for s in err_list:
            err = s["error_msg"][:80] if s["error_msg"] else "unknown"
            print(f"  {s['model']:<25s}  ERROR: {err}")

    print("=" * 75)
    print(f"所有结果文件保存在: {args.output_dir}/")
    print("=" * 75)


if __name__ == "__main__":
    main()