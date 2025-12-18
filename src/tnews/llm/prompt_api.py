from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from tqdm import tqdm

from ..data.io import save_test_predictions
from ..train.errors import save_error_cases
from ..train.metrics import evaluate_predictions, save_metrics


_LABEL_RE = re.compile(r"\b(\d{3})\b")


def _qubrid_chat_completion(messages: List[Dict]) -> str:
    api_key = os.getenv("QUBRID_API_KEY")
    url = os.getenv("QUBRID_URL", "https://platform.qubrid.com/api/v1/qubridai/chat/completions")
    model = os.getenv("QUBRID_MODEL", "deepseek-ai/deepseek-r1-distill-llama-70b")

    if not api_key:
        raise RuntimeError("需要设置环境变量 QUBRID_API_KEY")

    def _get_float(name: str, default: float) -> float:
        v = os.getenv(name)
        if v is None or v == "":
            return default
        return float(v)

    def _get_int(name: str, default: int) -> int:
        v = os.getenv(name)
        if v is None or v == "":
            return default
        return int(v)

    temperature = _get_float("QUBRID_TEMPERATURE", 0.3)
    top_p = _get_float("QUBRID_TOP_P", 1.0)
    max_tokens = _get_int("QUBRID_MAX_TOKENS", 10000)
    timeout_s = _get_int("QUBRID_TIMEOUT", 120)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "stream": True,
    }

    # Qubrid 返回为 SSE（data: {...}\n\n）
    # timeout 使用 (connect, read) 形式，避免长响应被 connect timeout 误伤
    r = requests.post(url, headers=headers, json=payload, timeout=(20, timeout_s), stream=True)
    try:
        r.raise_for_status()
    except requests.HTTPError as e:
        body = r.text
        raise RuntimeError(f"Qubrid API 请求失败: {e}; body={body[:2000]}") from e

    chunks: List[str] = []
    saw_any_data = False
    debug_keep = _get_int("QUBRID_DEBUG_KEEP", 20)
    recent_data_payloads: List[str] = []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not str(line).strip():
            continue
        if not str(line).startswith("data:"):
            continue

        saw_any_data = True
        payload_text = str(line)[len("data:"):].strip()

        if debug_keep > 0:
            recent_data_payloads.append(payload_text)
            if len(recent_data_payloads) > debug_keep:
                recent_data_payloads.pop(0)

        if payload_text == "[DONE]":
            break

        try:
            obj = json.loads(payload_text)
        except Exception as e:
            recent = "\n".join(recent_data_payloads[-5:])
            raise RuntimeError(
                "SSE data 块不是合法 JSON。"
                f"\n当前块(截断)：{payload_text[:2000]}"
                f"\n最近 {min(5, len(recent_data_payloads))} 个 data 块(截断)：\n{recent[:4000]}"
            ) from e

        # 兼容 OpenAI stream：choices[0].delta.content
        try:
            if "choices" in obj and obj["choices"]:
                choice0 = obj["choices"][0]
                delta = choice0.get("delta") or {}
                content = delta.get("content")
                if content:
                    chunks.append(content)
        except Exception as e:
            recent = "\n".join(recent_data_payloads[-5:])
            raise RuntimeError(
                "无法从 SSE 块提取内容。"
                f"\n当前块：{json.dumps(obj, ensure_ascii=False)[:2000]}"
                f"\n最近 {min(5, len(recent_data_payloads))} 个 data 块(截断)：\n{recent[:4000]}"
            ) from e

    if not saw_any_data:
        raise RuntimeError(
            "未收到 SSE data 块。"
            f"\nstatus={r.status_code}"
            f"\nheaders={dict(r.headers)}"
            f"\nbody(截断)：\n{r.text[:2000]}"
        )

    return "".join(chunks)


def _build_prompt(label2desc: Dict[str, str], shots: List[Tuple[str, str]], text: str) -> List[Dict]:
    label_lines = "\n".join([f"- {k}: {v}" for k, v in sorted(label2desc.items())])
    sys = (
        "你是一个中文短文本新闻分类器。"
        "给定文本，请从允许的 label 中选择最合适的一个 label(三位数字字符串)。"
        "只输出 label 数字，不要输出其它内容。\n\n"
        f"允许的标签如下：\n{label_lines}\n"
    )

    examples = "\n".join([f"文本：{t}\nlabel：{lab}" for t, lab in shots])
    user = f"示例：\n{examples}\n\n待分类文本：{text}\nlabel："

    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


def _parse_label(text: str, allowed: List[str]) -> Optional[str]:
    # 模型可能输出 <think>... 或解释文字；这里取“最后一个”出现的合法三位数字 label
    matches = _LABEL_RE.findall(text)
    for lab in reversed(matches):
        if lab in allowed:
            return lab
    return None


def run_prompt_api(args, splits: dict, out_dir: Path) -> None:
    label2id = splits["label2id"]
    id2label = splits["id2label"]
    label2desc = splits["label2desc"]

    allowed_labels = sorted(label2id.keys())

    # few-shot: 从训练集抽取
    train_x = splits["train"]["x"]
    train_y = splits["train"]["y"]

    shot_indices = np.random.choice(len(train_x), size=min(args.prompt_shots, len(train_x)), replace=False)
    shots = [(train_x[i], id2label[int(train_y[i])]) for i in shot_indices]

    # fallback: 训练集最多的类别
    majority_label_id = int(np.bincount(np.asarray(train_y, dtype=int)).argmax())
    majority_label = id2label[majority_label_id]

    def predict_texts(texts: List[str]) -> List[int]:
        preds: List[int] = []
        for t in tqdm(texts, desc="[PromptAPI] predict"):
            messages = _build_prompt(label2desc=label2desc, shots=shots, text=t)
            content = _qubrid_chat_completion(messages)
            lab = _parse_label(content, allowed_labels)
            if lab is None:
                # fallback: 选择训练集中最常见类
                lab = majority_label
            preds.append(label2id[lab])
        return preds

    labels = [splits["id2label"][i] for i in range(len(splits["id2label"]))]
    label_desc = [splits["label2desc"][label] for label in labels]

    if splits.get("test") is not None and splits["test"].get("y") is not None:
        n = min(args.prompt_max_samples, len(splits["test"]["x"]))
        x_test = splits["test"]["x"][:n]
        y_test = splits["test"]["y"][:n]
        y_pred = predict_texts(x_test)
        metrics_test = evaluate_predictions(y_true=y_test, y_pred=y_pred, labels=list(range(len(id2label))))
        metrics_test["note"] = f"prompt_max_samples={n}"
        save_metrics(
            metrics_test,
            out_dir / "metrics_test.json",
            labels=labels,
            label_desc=label_desc,
            cm_img_path=out_dir / "confusion_matrix_test.png"
        )
        save_error_cases(
            texts=x_test,
            y_true=y_test,
            y_pred=y_pred,
            id2label=id2label,
            out_path=out_dir / "errors_test.jsonl",
        )

    # unlabeled test prediction
    if splits.get("unlabeled_test") is not None and len(splits["unlabeled_test"].get("x", [])) > 0:
        n = min(args.prompt_max_samples, len(splits["unlabeled_test"]["x"]))
        x_u = splits["unlabeled_test"]["x"][:n]
        ids = splits["unlabeled_test"]["id"][:n]
        y_pred = predict_texts(x_u)
        save_test_predictions(ids=ids, y_pred=y_pred, id2label=id2label, out_path=out_dir / "pred_test.jsonl")
