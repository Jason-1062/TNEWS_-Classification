from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from ..data.io import save_test_predictions
from .errors import save_error_cases
from .metrics import evaluate_predictions, save_metrics
from .torch_common import resolve_device


class BertClsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int] | None):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int):
        item = {"text": self.texts[idx]}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def collate_fn(tokenizer, max_len: int):
    def _fn(batch):
        texts = [b["text"] for b in batch]
        out = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
        return out

    return _fn


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device) -> Tuple[float, List[int], List[int]]:
    model.eval()
    losses = []
    y_true: List[int] = []
    y_pred: List[int] = []

    for batch in loader:
        labels = batch.get("labels")
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        outputs = model(**batch)
        if labels is not None:
            losses.append(float(outputs.loss.item()))
            y_true.extend(labels.tolist())
        preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
        y_pred.extend(preds)

    return float(np.mean(losses)) if losses else 0.0, y_true, y_pred


def run_bert(args, splits: dict, out_dir: Path) -> None:
    device = resolve_device(args.device)

    num_classes = len(splits["id2label"])
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, local_files_only=True,
                                                               num_labels=num_classes)
    model.to(device)

    train_ds = BertClsDataset(splits["train"]["x"], splits["train"]["y"])
    val_ds = BertClsDataset(splits["val"]["x"], splits["val"]["y"])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn(tokenizer, args.max_len),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn(tokenizer, args.max_len),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    writer = SummaryWriter(log_dir=str(Path("runs") / (out_dir.name)))
    best_path = out_dir / "bert_best.pt"

    global_step = 0

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        train_losses = []
        train_accs = []

        for batch in tqdm(train_loader, desc=f"[BERT] epoch {epoch}"):
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            opt.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            opt.step()

            train_losses.append(float(loss.item()))
            preds = torch.argmax(outputs.logits, dim=-1)
            acc = float((preds == batch["labels"]).float().mean().item())
            train_accs.append(acc)

            writer.add_scalar("train/loss_step", float(loss.item()), global_step)
            writer.add_scalar("train/acc_step", acc, global_step)
            global_step += 1

        val_loss, y_true, y_pred = evaluate(model, val_loader, device)
        metrics_val = evaluate_predictions(y_true=y_true, y_pred=y_pred, labels=list(range(num_classes)))
        metrics_val["loss"] = val_loss

        writer.add_scalar("train/loss_epoch", float(np.mean(train_losses)), epoch)
        writer.add_scalar("train/acc_epoch", float(np.mean(train_accs)), epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/acc", metrics_val["accuracy"], epoch)
        writer.add_scalar("val/f1_macro", metrics_val["f1_macro"], epoch)

    writer.close()

    labels = [splits["id2label"][i] for i in range(len(splits["id2label"]))]
    label_desc = [splits["label2desc"][label] for label in labels]

    # test eval (if available)
    if splits.get("test") is not None and splits["test"].get("y") is not None:
        test_ds = BertClsDataset(splits["test"]["x"], splits["test"]["y"])
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn(tokenizer, args.max_len),
        )
        test_loss, y_true_t, y_pred_t = evaluate(model, test_loader, device)
        metrics_test = evaluate_predictions(y_true=y_true_t, y_pred=y_pred_t, labels=list(range(num_classes)))
        metrics_test["loss"] = test_loss
        save_metrics(
            metrics_test,
            out_dir / "metrics_test.json",
            labels=labels,
            label_desc=label_desc,
            cm_img_path=out_dir / "confusion_matrix_test.png"
        )
        save_error_cases(
            texts=splits["test"]["x"],
            y_true=y_true_t,
            y_pred=y_pred_t,
            id2label=splits["id2label"],
            out_path=out_dir / "errors_test.jsonl",
        )
