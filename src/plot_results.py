"""从 E1/E2 的 result.json 生成论文第 5 章结果图表。

用法（在仓库根目录运行）：
    python src/plot_results.py
    python src/plot_results.py --e1 outputs/e1/result.json --e2 outputs/e2/result.json --output-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

COLOR_E1 = "#1f77b4"
COLOR_E2 = "#d95f02"
LABEL_E1 = "E1 BERT 全量微调"
LABEL_E2 = "E2 Hard Prompt 微调"


def setup_style() -> None:
    """优先使用 Windows 自带中文字体，避免图表出现方框乱码。"""
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
    for name in candidates:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name] + candidates
            break
        except Exception:
            continue
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 200


def load_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(e1: dict, e2: dict, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    series = [(e1, LABEL_E1, COLOR_E1, "o"), (e2, LABEL_E2, COLOR_E2, "s")]

    for result, label, color, marker in series:
        epochs = [h["epoch"] for h in result["history"]]
        losses = [h["train_loss"] for h in result["history"]]
        f1s = [h["val"]["macro_f1"] for h in result["history"]]
        axes[0].plot(epochs, losses, marker=marker, linewidth=1.8, color=color, label=label)
        axes[1].plot(epochs, f1s, marker=marker, linewidth=1.8, color=color, label=label)
        best_epoch = int(result["best_epoch"])
        best_f1 = float(result["best_val_macro_f1"])
        axes[1].scatter([best_epoch], [best_f1], marker="*", s=190, color=color, edgecolor="white", zorder=5)

    max_epoch = max(len(e1["history"]), len(e2["history"]))
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, max_epoch + 1))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=9)

    axes[0].set_title("训练损失随 epoch 变化")
    axes[0].set_ylabel("训练损失（交叉熵）")
    axes[1].set_title("验证集 Macro-F1 随 epoch 变化（星标为最优）")
    axes[1].set_ylabel("验证集 Macro-F1")
    f1_values = [float(h["val"]["macro_f1"]) for result in (e1, e2) for h in result["history"]]
    y_min, y_max = min(f1_values), max(f1_values)
    pad = max(0.002, (y_max - y_min) * 0.15)
    axes[1].set_ylim(y_min - pad, y_max + pad)
    fig.suptitle("E1 与 E2 训练过程对比", fontsize=13)
    fig.tight_layout()
    out = output_dir / "fig5-1_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_test_metrics(e1: dict, e2: dict, output_dir: Path) -> Path:
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision（正面）"),
        ("recall", "Recall（正面）"),
        ("macro_f1", "Macro-F1"),
    ]
    labels = [m[1] for m in metrics]
    v1 = [float(e1["test"][m[0]]) for m in metrics]
    v2 = [float(e2["test"][m[0]]) for m in metrics]
    x = np.arange(len(metrics))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    b1 = ax.bar(x - width / 2, v1, width, label=LABEL_E1, color=COLOR_E1)
    b2 = ax.bar(x + width / 2, v2, width, label=LABEL_E2, color=COLOR_E2)
    for bars in (b1, b2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.4f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("测试集得分")
    # 两种方法整体接近，放大差异区间让读者能看清；图中标题与图注会注明纵轴非零起点。
    ax.set_ylim(0.80, 1.0)
    ax.set_title("E1 与 E2 测试集指标对比（纵轴放大显示：0.80–1.00）")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = output_dir / "fig5-2_test_metrics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices(e1: dict, e2: dict, output_dir: Path) -> Path:
    mats = [np.asarray(e1["test"]["confusion_matrix"]), np.asarray(e2["test"]["confusion_matrix"])]
    vmax = max(int(m.max()) for m in mats)
    class_names = ["负面 (0)", "正面 (1)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), layout="constrained")
    for ax, matrix, label in zip(axes, mats, ["E1 BERT 全量微调", "E2 Hard Prompt 微调"]):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for i in range(2):
            for j in range(2):
                value = int(matrix[i, j])
                pct = value / matrix[i].sum() * 100
                color = "white" if value > vmax * 0.55 else "black"
                ax.text(j, i, f"{value}\n({pct:.1f}%)", ha="center", va="center", fontsize=12, color=color)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([f"预测{n}" for n in class_names])
        ax.set_yticklabels([f"真实{n}" for n in class_names])
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_title(label)
    fig.colorbar(image, ax=axes, fraction=0.046, pad=0.04, label="样本数（括号内为该行占比）")
    total_samples = int(np.asarray(e1["test"]["confusion_matrix"]).sum())
    fig.suptitle(f"E1 与 E2 测试集混淆矩阵（{total_samples} 条）", fontsize=13)
    out = output_dir / "fig5-3_confusion_matrices.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_time(e1: dict, e2: dict, output_dir: Path) -> Path:
    t1 = float(e1["total_train_time_sec"])
    t2 = float(e2["total_train_time_sec"])
    mins = [t1 / 60, t2 / 60]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    bars = ax.bar([LABEL_E1, LABEL_E2], mins, width=0.55, color=[COLOR_E1, COLOR_E2])
    for bar, seconds, minutes in zip(bars, [t1, t2], mins):
        ax.annotate(f"{minutes:.1f} 分钟\n({seconds:.2f} s)", xy=(bar.get_x() + bar.get_width() / 2, minutes),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    pct = (t2 - t1) / t1 * 100
    ax.set_ylabel("4 个 epoch 训练计时合计 / 分钟")
    ax.set_title(f"E1 与 E2 训练开销对比（E2 较 E1 多 {pct:.1f}%）")
    ax.set_ylim(0, max(mins) * 1.22)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = output_dir / "fig5-4_training_time.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 E1/E2 论文结果图表")
    parser.add_argument("--e1", type=Path, default=Path("outputs/e1/result.json"))
    parser.add_argument("--e2", type=Path, default=Path("outputs/e2/result.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    setup_style()
    e1 = load_result(args.e1)
    e2 = load_result(args.e2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = [
        plot_training_curves(e1, e2, args.output_dir),
        plot_test_metrics(e1, e2, args.output_dir),
        plot_confusion_matrices(e1, e2, args.output_dir),
        plot_training_time(e1, e2, args.output_dir),
    ]
    for path in generated:
        print(f"已生成: {path}")


if __name__ == "__main__":
    main()
