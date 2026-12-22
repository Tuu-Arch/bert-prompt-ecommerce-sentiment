"""从公开许可（Apache-2.0）的 GitHub 数据集构造本文使用的分层抽样版本。

上游仓库：https://github.com/tyqiangz/multilingual-sentiment-datasets
固定 commit：0f4d140251eda600db2be6ecd8f92dce454be2b7
中文子集原始文件（Git LFS/原始 GitHub 大小，Windows 检出可能因换行符略有不同）：
    data/chinese/train.csv  120,000 行（负面/中性/正面各 40,000）
    data/chinese/valid.csv    3,000 行（各 1,000）
    data/chinese/test.csv     3,000 行（各 1,000）
原始标签为 negative / neutral / positive，source 字段均为 amazon_reviews_multi。

处理步骤：
1. 将 negative / neutral / positive 映射为 0 / 1 / 2；
2. 对规范化文本（html.unescape + 连续空白合并 + strip）做全局精确去重：
   同一文本若出现在多个 split，优先级为 test > val > train，只保留一处，避免数据泄漏；
3. 在每个官方 split 内按标签分层抽样：
   train 每类 3000 条、val 每类 500 条、test 每类 500 条；
4. 输出 12,000 行的三分类中间文件 data/raw/amazon_zh_reviews_12k.csv。
   后续 src/preprocess.py 会删除中性样本并映射为二分类（最终 train/val/test = 6000/1000/1000）。

用法：
    python src/prepare_dataset.py --upstream-dir data/external/chinese
    # 若上游文件不在默认目录，可用 --upstream-dir 指定包含 train.csv/valid.csv/test.csv 的目录
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

UPSTREAM_COMMIT = "0f4d140251eda600db2be6ecd8f92dce454be2b7"
UPSTREAM_REPO = "https://github.com/tyqiangz/multilingual-sentiment-datasets"
UPSTREAM_FILES = {"train": "train.csv", "val": "valid.csv", "test": "test.csv"}
LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}
LABEL_NAMES = {0: "负面", 1: "中性", 2: "正面"}
TARGET_COUNTS = {
    "train": {"negative": 3000, "neutral": 3000, "positive": 3000},
    "val": {"negative": 500, "neutral": 500, "positive": 500},
    "test": {"negative": 500, "neutral": 500, "positive": 500},
}
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", html.unescape(str(text))).strip()


def build_dataset(upstream_dir: Path, output_path: Path, seed: int = 42) -> dict:
    frames = []
    for split, filename in UPSTREAM_FILES.items():
        path = upstream_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"缺少上游文件: {path}")
        df = pd.read_csv(path, encoding="utf-8")
        needed = {"text", "label", "source"}
        if not needed.issubset(df.columns):
            raise ValueError(f"{path} 缺少字段 {needed - set(df.columns)}")
        unknown = set(df["label"].dropna().astype(str)) - set(LABEL_MAP)
        if unknown:
            raise ValueError(f"{path} 出现未知标签: {sorted(unknown)}")
        df = df[["text", "label", "source"]].copy()
        df["upstream_row"] = range(len(df))
        df["split"] = split
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full["text"] = full["text"].astype(str)
    clean = full["text"].map(normalize_for_dedup)
    full["_dedup_key"] = clean
    full["_priority"] = full["split"].map(SPLIT_PRIORITY)

    # 全局精确去重：同一规范化文本优先保留在测试集，其次验证集，最后训练集。
    dedup = (
        full.sort_values(["_priority", "split", "upstream_row"], kind="mergesort")
        .drop_duplicates("_dedup_key", keep="first")
        .copy()
    )

    stats: dict = {
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "seed": seed,
        "upstream_rows": {s: int((full["split"] == s).sum()) for s in ("train", "val", "test")},
        "upstream_label_counts": full["label"].value_counts().to_dict(),
        "cross_split_dedup": "exact match on html.unescape + collapsed whitespace + strip; priority test > val > train",
        "rows_removed_by_global_dedup": int(len(full) - len(dedup)),
        "rows_after_dedup": {s: int((dedup["split"] == s).sum()) for s in ("train", "val", "test")},
        "label_counts_after_dedup": dedup["label"].value_counts().to_dict(),
    }

    sampled = []
    for split in ("train", "val", "test"):
        for source_label, target_n in TARGET_COUNTS[split].items():
            pool = dedup[(dedup["split"] == split) & (dedup["label"] == source_label)].sort_values("upstream_row")
            if len(pool) < target_n:
                raise ValueError(f"{split}/{source_label} 去重后仅 {len(pool)} 条，不足抽样 {target_n} 条")
            sampled.append(pool.sample(n=target_n, random_state=seed))

    result = pd.concat(sampled, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    result["label_id"] = result["label"].map(LABEL_MAP)
    result["label_name"] = result["label_id"].map(LABEL_NAMES)
    result["split"] = result["split"].astype(str)
    result["source"] = result["source"].astype(str)
    result = result.sort_values(["split", "label_id", "upstream_row"], kind="mergesort").reset_index(drop=True)
    result.insert(0, "id", [f"{s}_{i + 1:05d}" for s, i in zip(result["split"], result.groupby("split").cumcount())])

    output_cols = ["id", "text", "label_id", "label_name", "split", "source", "upstream_row"]
    out = result[output_cols].rename(columns={"label_id": "label"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False, encoding="utf-8")

    stats["sampled_rows"] = int(len(out))
    stats["sampled_label_counts"] = out["label"].value_counts().sort_index().to_dict()
    stats["sampled_split_counts"] = out["split"].value_counts().to_dict()
    stats["sampled_split_x_label"] = pd.crosstab(out["split"], out["label"]).to_dict()
    stats["output"] = str(output_path)
    stats_path = output_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="构造公开 Apache-2.0 评论数据的 12k 三分类分层抽样版本")
    parser.add_argument("--upstream-dir", type=Path, default=Path("data/external/chinese"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/amazon_zh_reviews_12k.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    stats = build_dataset(args.upstream_dir, args.output, args.seed)
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
