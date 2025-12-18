import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_labels(path: Path) -> Tuple[Dict[str, int], Dict[int, str], Dict[str, str]]:
    """Returns (label2id, id2label, label2desc)."""
    rows = read_jsonl(path)
    labels = sorted({r["label"] for r in rows})
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    label2desc = {r["label"]: r.get("label_desc", "") for r in rows}
    return label2id, id2label, label2desc


def save_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_test_predictions(ids: List[Any], y_pred: List[int], id2label: Dict[int, str], out_path: Path) -> None:
    rows = []
    for sample_id, pred in zip(ids, y_pred):
        rows.append({"id": sample_id, "label": id2label[int(pred)]})
    save_jsonl(rows, out_path)
