"""人工模板 + 标签词映射的 Hard Prompt 微调（E2）。

用法：
    python src/prompt_train.py --config configs/prompt.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_label_word_ids(tokenizer, label_words: dict) -> dict[int, list[int]]:
    """校验每个标签词都是单个 token，返回 类别 -> 标签词 token id 列表。"""
    resolved: dict[int, list[int]] = {}
    for label, words in label_words.items():
        ids = []
        for word in words:
            token_ids = tokenizer.encode(word, add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(
                    f"标签词 {word!r} 被拆成 {len(token_ids)} 个 token {token_ids}，请改用单 token 标签词"
                )
            ids.append(token_ids[0])
        resolved[int(label)] = ids
    return resolved


class PromptDataset(Dataset):
    def __init__(self, csv_path: Path, tokenizer, template: str, max_length: int = 128):
        df = pd.read_csv(csv_path, encoding="utf-8")
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.template = template
        self.max_length = max_length
        self.mask_token_id = tokenizer.mask_token_id

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        prefix, suffix = self.template.split("{text}")
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        text_ids = self.tokenizer.encode(self.texts[idx], add_special_tokens=False)
        # 截断时只截断评论正文，保证模板与 [MASK] 始终保留在序列内。
        budget = self.max_length - len(prefix_ids) - len(suffix_ids) - 2
        if budget < 0:
            raise ValueError(f"模板过长：max_length={self.max_length} 无法容纳模板")
        input_ids = (
            [self.tokenizer.cls_token_id]
            + prefix_ids
            + text_ids[:budget]
            + suffix_ids
            + [self.tokenizer.sep_token_id]
        )
        mask_positions = [i for i, tid in enumerate(input_ids) if tid == self.mask_token_id]
        if len(mask_positions) != 1:
            raise ValueError(
                f"样本 {idx} 的模板中应恰好有 1 个 [MASK]，实际 {len(mask_positions)} 个"
            )
        pad_len = self.max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
            "mask_pos": torch.tensor(mask_positions[0], dtype=torch.long),
        }


def build_dataloader(
    csv_path: Path,
    tokenizer,
    template: str,
    max_length: int,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    dataset = PromptDataset(csv_path, tokenizer, template, max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device, label_word_ids: dict[int, list[int]]) -> dict:
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            labels_batch = batch.pop("labels")
            mask_pos = batch.pop("mask_pos")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            mask_logits = logits[torch.arange(logits.size(0), device=device), mask_pos.to(device)]
            probs = torch.softmax(mask_logits, dim=-1)
            class_scores = torch.stack(
                [probs[:, ids].sum(dim=-1) for _, ids in sorted(label_word_ids.items())], dim=-1
            )
            preds.extend(class_scores.argmax(dim=-1).cpu().tolist())
            labels.extend(labels_batch.tolist())
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hard Prompt 微调（人工模板 + 标签词映射）")
    parser.add_argument("--config", type=Path, default=Path("configs/prompt.yaml"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--template", type=str, default=None)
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
    if args.template is not None:
        cfg["template"] = args.template

    set_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data_dir"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    label_word_ids = resolve_label_word_ids(tokenizer, cfg["label_words"])
    model = AutoModelForMaskedLM.from_pretrained(cfg["model_name"]).to(device)

    batch_size = int(cfg["batch_size"])
    max_length = int(cfg["max_length"])
    template = cfg["template"]
    train_loader = build_dataloader(
        data_dir / "train.csv", tokenizer, template, max_length, batch_size, shuffle=True
    )
    val_loader = build_dataloader(data_dir / "val.csv", tokenizer, template, max_length, batch_size)
    test_loader = build_dataloader(data_dir / "test.csv", tokenizer, template, max_length, batch_size)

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
            labels = batch.pop("labels")
            mask_pos = batch.pop("mask_pos")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            mask_logits = logits[torch.arange(logits.size(0), device=device), mask_pos.to(device)]
            target_ids = torch.tensor(
                [label_word_ids[int(y)][0] for y in labels.tolist()], dtype=torch.long, device=device
            )
            loss = torch.nn.functional.cross_entropy(mask_logits, target_ids)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        train_time = time.perf_counter() - start
        val_metrics = evaluate(model, val_loader, device, label_word_ids)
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
            f"time={train_time:.1f}s",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_metrics["macro_f1"], epoch, 0
            model.save_pretrained(output_dir / "best_model")
            tokenizer.save_pretrained(output_dir / "best_model")
        else:
            bad_epochs += 1
            if bad_epochs >= int(cfg.get("patience", 2)):
                break

    best_model_dir = output_dir / "best_model"
    if best_epoch > 0 and best_model_dir.exists():
        model = AutoModelForMaskedLM.from_pretrained(best_model_dir).to(device)

    test_metrics = evaluate(model, test_loader, device, label_word_ids)
    result = {
        "model_name": cfg["model_name"],
        "method": "hard_prompt",
        "template": template,
        "label_words": cfg["label_words"],
        "label_word_ids": {str(k): v for k, v in label_word_ids.items()},
        "device": str(device),
        "seed": int(cfg["seed"]),
        "batch_size": batch_size,
        "max_length": max_length,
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
