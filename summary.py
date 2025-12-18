from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"


_METRIC_KEYS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
]

_TIME_RE = re.compile(r"训练总耗时:\s*([0-9]+(?:\.[0-9]+)?)\s*秒")
_GPU_RE = re.compile(r"使用显卡:\s*(.*)")


@dataclass(frozen=True)
class RunSummary:
    run_name: str
    model: str
    train_time_s: Optional[float]
    gpu: Optional[str]
    metrics: Dict[str, Optional[float]]


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v))
    except Exception:
        return None


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_train_time(path: Path) -> tuple[Optional[float], Optional[str]]:
    if not path.exists():
        return None, None
    txt = path.read_text(encoding="utf-8", errors="replace")
    t = None
    m = _TIME_RE.search(txt)
    if m:
        t = _safe_float(m.group(1))
    gpu = None
    m2 = _GPU_RE.search(txt)
    if m2:
        gpu = m2.group(1).strip() or None
    return t, gpu


def _iter_run_dirs(outputs_dir: Path) -> Iterable[Path]:
    if not outputs_dir.exists():
        return []
    for p in sorted(outputs_dir.iterdir()):
        if p.is_dir():
            yield p


def _load_run(run_dir: Path) -> Optional[RunSummary]:
    metrics_path = run_dir / "metrics_test.json"
    args_path = run_dir / "args.json"
    train_time_path = run_dir / "train_time.txt"

    if not metrics_path.exists():
        return None

    metrics_json = _read_json(metrics_path)
    args_json: Dict[str, Any] = _read_json(args_path) if args_path.exists() else {}

    run_name = run_dir.name
    model = str(args_json.get("model") or run_name)

    train_time_s, gpu = _parse_train_time(train_time_path)

    metrics: Dict[str, Optional[float]] = {}
    for k in _METRIC_KEYS:
        metrics[k] = _safe_float(metrics_json.get(k))

    return RunSummary(
        run_name=run_name,
        model=model,
        train_time_s=train_time_s,
        gpu=gpu,
        metrics=metrics,
    )


def _fmt(x: Optional[float], ndigits: int = 4) -> str:
    if x is None:
        return "-"
    return f"{x:.{ndigits}f}"


def _fmt_time_s(x: Optional[float]) -> str:
    if x is None:
        return "-"
    # 统一保留 2 位小数
    return f"{x:.2f}"


def _to_markdown(rows: List[RunSummary]) -> str:
    headers = ["run_name", "model", *_METRIC_KEYS, "train_time_s", "gpu"]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]

    for r in rows:
        line = [
            r.run_name,
            r.model,
            *[_fmt(r.metrics.get(k)) for k in _METRIC_KEYS],
            _fmt_time_s(r.train_time_s),
            (r.gpu or "-"),
        ]
        lines.append("| " + " | ".join(line) + " |")

    return "\n".join(lines) + "\n"


def main() -> None:
    runs: List[RunSummary] = []
    for run_dir in _iter_run_dirs(OUTPUTS_DIR):
        r = _load_run(run_dir)
        if r is not None:
            runs.append(r)

    if not runs:
        raise SystemExit(f"未找到测试集指标文件: {OUTPUTS_DIR}/**/metrics_test.json")

    md = _to_markdown(runs)
    print(md)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUTS_DIR / "summary_test_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_name", "model", *_METRIC_KEYS, "train_time_s", "gpu"])
        for r in runs:
            w.writerow(
                [
                    r.run_name,
                    r.model,
                    *[r.metrics.get(k) for k in _METRIC_KEYS],
                    r.train_time_s,
                    r.gpu,
                ]
            )

    md_path = OUTPUTS_DIR / "summary_test_metrics.md"
    md_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
