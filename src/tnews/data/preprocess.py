from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .io import read_jsonl, read_labels
from .text import clean_text
from ..utils.seed import set_seed


@dataclass
class SplitData:
    x: List[str]
    y: Optional[List[int]] = None
    id: Optional[List[int]] = None


def _load_labeled(path: Path, label2id: Dict[str, int]) -> SplitData:
    rows = read_jsonl(path)
    x: List[str] = []
    y: List[int] = []
    for r in rows:
        sent = clean_text(r.get("sentence", ""))
        kw = clean_text(r.get("keywords", ""))
        text = sent if not kw else f"{sent} [KW] {kw}"
        x.append(text)
        y.append(label2id[r["label"]])
    return SplitData(x=x, y=y)


def _load_unlabeled(path: Path) -> SplitData:
    rows = read_jsonl(path)
    x: List[str] = []
    ids: List[int] = []
    for r in rows:
        sent = clean_text(r.get("sentence", ""))
        kw = clean_text(r.get("keywords", ""))
        text = sent if not kw else f"{sent} [KW] {kw}"
        x.append(text)
        ids.append(r.get("id"))
    return SplitData(x=x, id=ids)


def build_splits(
        data_dir: Path
) -> Dict:
    """Load splits for training/eval from fixed files."""
    data_dir = Path(data_dir)

    labels_path = data_dir / "labels.json"
    train_path = data_dir / "train.json"
    dev_path = data_dir / "dev.json"
    test_path = data_dir / "test.json"

    label2id, id2label, label2desc = read_labels(labels_path)

    # Load original train data
    train_data = _load_labeled(train_path, label2id)

    # Randomly split train into train and dev (20% dev)
    indices = np.arange(len(train_data.x))
    np.random.shuffle(indices)
    dev_size = int(0.2 * len(indices))
    dev_indices = indices[:dev_size]
    train_indices = indices[dev_size:]

    train_split = SplitData(
        x=[train_data.x[i] for i in train_indices],
        y=[train_data.y[i] for i in train_indices]
    )
    dev_split = SplitData(
        x=[train_data.x[i] for i in dev_indices],
        y=[train_data.y[i] for i in dev_indices]
    )

    # Original dev as test
    test_split = _load_labeled(dev_path, label2id)

    splits: Dict = {
        "label2id": label2id,
        "id2label": id2label,
        "label2desc": label2desc,
        "train": train_split.__dict__,
        "val": dev_split.__dict__,
        "test": test_split.__dict__,
    }

    return splits
