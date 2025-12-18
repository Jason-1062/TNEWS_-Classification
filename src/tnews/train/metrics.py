from __future__ import annotations

import json
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def evaluate_predictions(y_true: List[int], y_pred: List[int], labels: Optional[List[int]] = None) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="micro", zero_division=0
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report = classification_report(y_true_arr, y_pred_arr, digits=4, zero_division=0, output_dict=True)

    return {
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "f1_micro": float(f1_micro),
        "confusion_matrix": cm,
        "classification_report": report,
        "num_samples": int(len(y_true)),
    }


def save_metrics(metrics: Dict[str, Any], path: Path, labels: Optional[list] = None, label_desc: Optional[list] = None, cm_img_path: Path = None) -> None:
    # 保存除混淆矩阵外的其他指标到json
    metrics_to_save = dict(metrics)
    cm = metrics_to_save.pop("confusion_matrix", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics_to_save, f, ensure_ascii=False, indent=2)
    # 保存混淆矩阵为图片
    if cm is not None and cm_img_path is not None:
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.colorbar()
        if labels is not None:
            tick_marks = np.arange(len(labels))
            label_desc = label_desc if label_desc is not None else labels
            plt.xticks(tick_marks, label_desc, rotation=45, ha='right')
            plt.yticks(tick_marks, label_desc)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        # 在每个格子上标注数字
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], 'd'),
                         ha="center", va="center",
                         color="white" if cm[i, j] > thresh else "black")
        plt.tight_layout()
        plt.savefig(str(cm_img_path))
        plt.close()
