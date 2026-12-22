"""BERT 全量微调基线训练脚本。

用法：
    python src/train.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dataset import build_dataloader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device) -> dict:
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            labels.extend(batch["labels"].cpu().tolist())
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="BERT 全量微调基线")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.data_dir is not None:
        cfg["data_dir"] = str(args.data_dir)
    if args.output_dir is not None:
        cfg["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.max_length is not None:
        cfg["max_length"] = args.max_length
    if args.seed is not None:
        cfg["seed"] = args.seed

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data_dir"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"], num_labels=int(cfg["num_labels"])
    ).to(device)

    batch_size = int(cfg["batch_size"])
    train_loader = build_dataloader(
        data_dir / "train.csv", tokenizer, int(cfg["max_length"]), batch_size, shuffle=True
    )
    val_loader = build_dataloader(data_dir / "val.csv", tokenizer, int(cfg["max_length"]), batch_size)
    test_loader = build_dataloader(data_dir / "test.csv", tokenizer, int(cfg["max_length"]), batch_size)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"])
    )
    total_steps = len(train_loader) * int(cfg["epochs"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * float(cfg["warmup_ratio"])), total_steps
    )

    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    history = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        start = time.perf_counter()
        total_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        train_time = time.perf_counter() - start
        val_metrics = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_loader),
                "train_time_sec": train_time,
                "val": val_metrics,
            }
        )
        print(
            f"epoch {epoch}: loss={total_loss / len(train_loader):.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"time={train_time:.1f}s"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_metrics["macro_f1"], epoch, 0
            model.save_pretrained(output_dir / "best_model")
            tokenizer.save_pretrained(output_dir / "best_model")
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg.get("patience", 2)):
                break

    # 用验证集 Macro-F1 最优的 checkpoint 做最终测试，而不是用最后一个 epoch 的模型。
    best_model_dir = output_dir / "best_model"
    if best_epoch > 0 and best_model_dir.exists():
        model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(device)

    test_metrics = evaluate(model, test_loader, device)
    result = {
        "model_name": cfg["model_name"],
        "device": str(device),
        "seed": int(cfg["seed"]),
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "test": test_metrics,
        "history": history,
        "total_train_time_sec": sum(h["train_time_sec"] for h in history),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
