from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import jieba
import matplotlib

# 服务器环境可能无 GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class SplitStats:
    name: str
    num_samples: int
    has_label: bool
    label_counts: Dict[str, int]
    sentence_len_chars: np.ndarray
    keywords_nonempty: int


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_labels(labels_path: Path) -> Dict[str, str]:
    label2desc: Dict[str, str] = {}
    for obj in read_jsonl(labels_path):
        label2desc[str(obj["label"])]= str(obj.get("label_desc", ""))
    return label2desc


def _safe_keywords_nonempty(v: Any) -> bool:
    if v is None:
        return False
    s = str(v).strip()
    return len(s) > 0


def compute_split_stats(name: str, path: Path) -> SplitStats:
    label_counts: Counter[str] = Counter()
    lengths: List[int] = []
    keywords_nonempty = 0
    has_label = False

    for obj in read_jsonl(path):
        sent = str(obj.get("sentence", ""))
        lengths.append(len(sent))

        if _safe_keywords_nonempty(obj.get("keywords")):
            keywords_nonempty += 1

        if "label" in obj:
            has_label = True
            label_counts[str(obj["label"])]+= 1

    return SplitStats(
        name=name,
        num_samples=len(lengths),
        has_label=has_label,
        label_counts=dict(label_counts),
        sentence_len_chars=np.asarray(lengths, dtype=int),
        keywords_nonempty=keywords_nonempty,
    )


def length_summary(arr: np.ndarray) -> Dict[str, float]:
    if arr.size == 0:
        return {"mean": math.nan, "median": math.nan, "p95": math.nan, "max": math.nan}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def plot_length_hist(arr: np.ndarray, title: str, out_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.hist(arr, bins=50)
    plt.title(title)
    plt.xlabel("sentence length (chars)")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_label_bar(label_counts: Dict[str, int], label2desc: Dict[str, str], title: str, out_path: Path) -> None:
    items = sorted(label_counts.items(), key=lambda x: x[0])
    labels = [f"{k}:{label2desc.get(k,'')}" for k, _ in items]
    values = [v for _, v in items]

    plt.figure(figsize=(10, 4))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=45, ha="right", fontsize=8)
    plt.title(title)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def top_char_and_word_counts(
    train_path: Path,
    top_k: int,
    max_word_samples: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    char_counter: Counter[str] = Counter()
    word_counter: Counter[str] = Counter()

    for i, obj in enumerate(read_jsonl(train_path)):
        sent = str(obj.get("sentence", ""))
        # 字频：全量
        char_counter.update([c for c in sent if c.strip()])

        # 词频：只对前 max_word_samples 做分词，避免太慢
        if i < max_word_samples:
            for w in jieba.lcut(sent, cut_all=False):
                w = w.strip()
                if not w:
                    continue
                # 过滤纯标点/很短的 token
                if len(w) == 1 and (not w.isalnum()):
                    continue
                word_counter[w] += 1

    top_chars = char_counter.most_common(top_k)
    top_words = word_counter.most_common(top_k)
    return top_chars, top_words


def md_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    header = rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join(["---"] * len(header)) + "|",
    ]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Basic analysis for TNEWS dataset")
    ap.add_argument("--data_dir", type=str, default="data/tnews_public")
    ap.add_argument("--out_dir", type=str, default="outputs/dataset_analysis")
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--max_word_samples", type=int, default=20000, help="word freq uses only first N train samples")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_path = data_dir / "labels.json"
    train_path = data_dir / "train.json"
    dev_path = data_dir / "dev.json"
    test_path = data_dir / "test.json"

    label2desc = load_labels(labels_path)

    train_stats = compute_split_stats("train", train_path)
    dev_stats = compute_split_stats("dev", dev_path)
    test_stats = compute_split_stats("test", test_path)

    # plots
    plot_length_hist(train_stats.sentence_len_chars, "Train sentence length", out_dir / "len_hist_train.png")
    plot_length_hist(dev_stats.sentence_len_chars, "Dev sentence length", out_dir / "len_hist_dev.png")
    plot_length_hist(test_stats.sentence_len_chars, "Test sentence length", out_dir / "len_hist_test.png")

    if train_stats.has_label:
        plot_label_bar(train_stats.label_counts, label2desc, "Train label distribution", out_dir / "label_dist_train.png")
    if dev_stats.has_label:
        plot_label_bar(dev_stats.label_counts, label2desc, "Dev label distribution", out_dir / "label_dist_dev.png")

    top_chars, top_words = top_char_and_word_counts(
        train_path=train_path,
        top_k=args.top_k,
        max_word_samples=args.max_word_samples,
    )

    # markdown report
    parts: List[str] = []
    parts.append("# TNEWS 数据集基本分析\n")
    parts.append(f"数据目录：`{data_dir}`\n")
    parts.append("## 1. 数据概况\n")

    overview_rows = [["split", "num_samples", "has_label", "keywords_nonempty_rate"]]
    for s in [train_stats, dev_stats, test_stats]:
        rate = s.keywords_nonempty / s.num_samples if s.num_samples else 0.0
        overview_rows.append([
            s.name,
            str(s.num_samples),
            "yes" if s.has_label else "no",
            f"{rate:.2%}",
        ])
    parts.append(md_table(overview_rows))

    parts.append("## 2. 句子长度（字符数）\n")
    len_rows = [["split", "mean", "median", "p95", "max"]]
    for s in [train_stats, dev_stats, test_stats]:
        sm = length_summary(s.sentence_len_chars)
        len_rows.append([
            s.name,
            f"{sm['mean']:.2f}",
            f"{sm['median']:.2f}",
            f"{sm['p95']:.2f}",
            f"{sm['max']:.0f}",
        ])
    parts.append(md_table(len_rows))
    parts.append("生成的长度分布图：len_hist_train.png / len_hist_dev.png / len_hist_test.png\n")

    parts.append("## 3. 标签分布（train/dev）\n")
    for s in [train_stats, dev_stats]:
        if not s.has_label:
            continue
        total = sum(s.label_counts.values())
        rows = [["label", "label_desc", "count", "ratio"]]
        for lab, cnt in sorted(s.label_counts.items(), key=lambda x: x[0]):
            rows.append([lab, label2desc.get(lab, ""), str(cnt), f"{(cnt/total if total else 0.0):.2%}"])
        parts.append(f"### {s.name}\n")
        parts.append(md_table(rows))
    parts.append("生成的标签分布图：label_dist_train.png / label_dist_dev.png\n")

    parts.append("## 4. 训练集 Top 频次字符/词\n")
    parts.append(f"词频统计仅使用训练集前 {args.max_word_samples} 条进行分词（避免过慢）。\n")

    rows_c = [["rank", "char", "count"]]
    for i, (c, n) in enumerate(top_chars, 1):
        rows_c.append([str(i), c, str(n)])
    parts.append("### Top 字符\n")
    parts.append(md_table(rows_c))

    rows_w = [["rank", "word", "count"]]
    for i, (w, n) in enumerate(top_words, 1):
        rows_w.append([str(i), w, str(n)])
    parts.append("### Top 词\n")
    parts.append(md_table(rows_w))

    report_path = out_dir / "summary.md"
    report_path.write_text("\n".join(parts), encoding="utf-8")

    print(f"Wrote report to: {report_path}")
    print(f"Figures saved under: {out_dir}")


if __name__ == "__main__":
    main()
