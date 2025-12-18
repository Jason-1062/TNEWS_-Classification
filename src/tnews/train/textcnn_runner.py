from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..data.text import tokenize_char, tokenize_jieba
from ..data.io import save_test_predictions
from ..models.textcnn import TextCNN
from .errors import save_error_cases
from .metrics import evaluate_predictions, save_metrics
from .torch_common import resolve_device

PAD = "[PAD]"
UNK = "[UNK]"


def build_vocab(tokenized: List[List[str]], min_freq: int = 1, max_size: int = 50000) -> Dict[str, int]:
    counter = Counter()
    for toks in tokenized:
        counter.update(toks)

    vocab = {PAD: 0, UNK: 1}
    for tok, freq in counter.most_common():
        if freq < min_freq:
            continue
        if tok in vocab:
            continue
        vocab[tok] = len(vocab)
        if len(vocab) >= max_size:
            break
    return vocab


def encode(tokens: List[str], vocab: Dict[str, int], max_len: int) -> List[int]:
    ids = [vocab.get(t, vocab[UNK]) for t in tokens][:max_len]
    if len(ids) < max_len:
        ids = ids + [vocab[PAD]] * (max_len - len(ids))
    return ids


class TextCnnDataset(Dataset):
    def __init__(self, x: List[str], y: List[int], vocab: Dict[str, int], max_len: int, tokenizer: str):
        self.x = x
        self.y = y
        self.vocab = vocab
        self.max_len = max_len
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx: int):
        text = self.x[idx]
        if self.tokenizer == "char":
            toks = tokenize_char(text)
        elif self.tokenizer == "jieba":
            toks = tokenize_jieba(text)
        else:
            raise ValueError(self.tokenizer)
        input_ids = torch.tensor(encode(toks, self.vocab, self.max_len), dtype=torch.long)
        label = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return {"input_ids": input_ids, "labels": label}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, List[int], List[int]]:
    model.eval()
    losses = []
    y_true: List[int] = []
    y_pred: List[int] = []
    loss_fn = nn.CrossEntropyLoss()

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids)
        loss = loss_fn(logits, labels)
        losses.append(loss.item())
        preds = torch.argmax(logits, dim=-1)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    return float(np.mean(losses)) if losses else 0.0, y_true, y_pred


def run_textcnn(args, splits: dict, out_dir: Path) -> None:
    device = resolve_device(args.device)

    x_train, y_train = splits["train"]["x"], splits["train"]["y"]
    x_val, y_val = splits["val"]["x"], splits["val"]["y"]

    tok_fn = tokenize_char if args.tokenizer == "char" else tokenize_jieba
    tokenized_train = [tok_fn(t) for t in x_train]
    vocab = build_vocab(tokenized_train)

    with (out_dir / "textcnn_vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)

    train_ds = TextCnnDataset(x_train, y_train, vocab=vocab, max_len=args.max_len, tokenizer=args.tokenizer)
    val_ds = TextCnnDataset(x_val, y_val, vocab=vocab, max_len=args.max_len, tokenizer=args.tokenizer)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    kernel_sizes = [int(x) for x in args.kernel_sizes.split(",") if x.strip()]
    num_classes = len(splits["id2label"])

    model = TextCNN(
        vocab_size=len(vocab),
        num_classes=num_classes,
        embed_dim=args.embed_dim,
        num_filters=args.num_filters,
        kernel_sizes=kernel_sizes,
        dropout=args.dropout,
        pad_id=vocab[PAD],
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    writer = SummaryWriter(log_dir=str(Path("runs") / (out_dir.name)))

    best_val_f1 = -1.0
    best_path = out_dir / "textcnn_best.pt"
    patience = args.patience
    patience_counter = 0

    global_step = 0

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        train_losses = []
        train_accs = []

        for batch in tqdm(train_loader, desc=f"[TextCNN] epoch {epoch}"):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            opt.zero_grad()
            logits = model(input_ids)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()

            train_losses.append(loss.item())
            acc = float((torch.argmax(logits, dim=-1) == labels).float().mean().item())
            train_accs.append(acc)

            writer.add_scalar("train/loss_step", loss.item(), global_step)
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

        if metrics_val["f1_macro"] > best_val_f1:
            best_val_f1 = metrics_val["f1_macro"]
            torch.save({"model": model.state_dict()}, best_path)
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= patience:
            early_stop_msg = f"Early stopping at epoch {epoch} (no improvement in f1_macro for {patience} epochs)"
            print(early_stop_msg)
            # 记录早停信息到 train_time.txt
            with open(out_dir / "train_time.txt", "a", encoding="utf-8") as f:
                f.write(early_stop_msg + "\n")
            break

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    writer.close()

    labels = [splits["id2label"][i] for i in range(len(splits["id2label"]))]
    label_desc = [splits["label2desc"][label] for label in labels]

    # test eval (if available)
    if splits.get("test") is not None and splits["test"].get("y") is not None:
        test_ds = TextCnnDataset(splits["test"]["x"], splits["test"]["y"], vocab=vocab, max_len=args.max_len,
                                 tokenizer=args.tokenizer)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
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
