"""数据预处理：清洗、剔除中性样本、标签映射，严格沿用原始 split。

用法：
    python src/preprocess.py --input data/raw/amazon_zh_reviews_12k.csv --output-dir data/processed
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABEL_MAP = {0: 0, 2: 1}  # 0 负面 -> 0，2 正面 -> 1
LABEL_NAMES = {0: "负向", 1: "正向"}
EXPECTED = {"train": 6000, "val": 1000, "test": 1000}
EXPECTED_TOTAL = 8000

_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="预处理亚马逊中文评论抽样数据（三分类转二分类）")
    parser.add_argument("--input", type=Path, default=Path("data/raw/amazon_zh_reviews_12k.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--max-per-split",
        type=int,
        default=None,
        help="仅冒烟测试用：对每个 split 按 label 分层最多抽取这么多条；默认不抽样",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.input, encoding="utf-8-sig")
    raw_rows = len(df)
    df["text"] = df["text"].astype(str).map(clean_text)
    df = df[df["label"].isin(LABEL_MAP)].copy()
    df["label"] = df["label"].map(LABEL_MAP).astype(int)
    df["label_name"] = df["label"].map(LABEL_NAMES)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict = {
        "raw_rows": int(raw_rows),
        "binary_rows": int(len(df)),
        "max_per_split": args.max_per_split,
        "seed": args.seed,
    }
    for name in ("train", "val", "test"):
        part = df[df["split"] == name].reset_index(drop=True)
        if args.max_per_split is not None and len(part) > args.max_per_split:
            part, _ = train_test_split(
                part,
                train_size=args.max_per_split,
                stratify=part["label"],
                random_state=args.seed,
            )
            part = part.reset_index(drop=True)
        part[["text", "label", "label_name"]].to_csv(
            args.output_dir / f"{name}.csv", index=False, encoding="utf-8"
        )
        stats[f"{name}_rows"] = int(len(part))
        stats[f"{name}_label_counts"] = {
            str(k): int(v) for k, v in part["label"].value_counts().sort_index().items()
        }

    (args.output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    if args.max_per_split is None:
        assert stats["binary_rows"] == EXPECTED_TOTAL, f"二分类总数应为 {EXPECTED_TOTAL}，实际 {stats['binary_rows']}"
        for name, expected in EXPECTED.items():
            actual = stats[f"{name}_rows"]
            assert actual == expected, f"{name} 应为 {expected}，实际 {actual}"
        print(f"数量校验通过：train={EXPECTED['train']}, val={EXPECTED['val']}, test={EXPECTED['test']}, total={EXPECTED_TOTAL}")
    else:
        for name in ("train", "val", "test"):
            assert stats[f"{name}_rows"] <= args.max_per_split
        print(f"冒烟抽样数量校验通过：每个 split 不超过 {args.max_per_split} 条")


if __name__ == "__main__":
    main()
