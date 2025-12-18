from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional


def save_error_cases(
    texts: List[str],
    y_true: List[int],
    y_pred: List[int],
    id2label: Dict[int, str],
    out_path: Path,
    max_samples: int = 100,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for t, yt, yp in zip(texts, y_true, y_pred):
            if int(yt) == int(yp):
                continue
            row = {
                "text": t,
                "true_id": int(yt),
                "pred_id": int(yp),
                "true_label": id2label[int(yt)],
                "pred_label": id2label[int(yp)],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n >= max_samples:
                break
