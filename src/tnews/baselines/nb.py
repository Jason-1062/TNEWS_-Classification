from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def _jieba_tokenizer(text: str):
    try:
        import jieba
    except Exception as e:
        raise RuntimeError("vectorizer=word 需要安装 jieba") from e
    return [t for t in jieba.lcut(text) if t.strip()]


def _build_pipeline(vectorizer: str, ngram_max: int) -> Pipeline:
    if vectorizer == "char":
        vec = CountVectorizer(analyzer="char", ngram_range=(1, ngram_max))
    elif vectorizer == "word":
        vec = CountVectorizer(tokenizer=_jieba_tokenizer, ngram_range=(1, 1))
    else:
        raise ValueError(f"Unknown vectorizer: {vectorizer}")
    clf = MultinomialNB()
    return Pipeline([("vec", vec), ("clf", clf)])


def train_eval_nb(
    splits: dict,
    vectorizer: str,
    ngram_max: int,
    out_dir: Path,
) -> Tuple[List[int], List[int], List[str]]:
    x_train = splits["train"]["x"]
    y_train = splits["train"]["y"]
    x_val = splits["val"]["x"]
    y_val = splits["val"]["y"]

    pipe = _build_pipeline(vectorizer=vectorizer, ngram_max=ngram_max)
    pipe.fit(x_train, y_train)

    model_path = out_dir / "nb_model.joblib"
    joblib.dump(pipe, model_path)

    y_val_pred = pipe.predict(x_val).tolist()
    return y_val_pred, y_val, x_val


def predict_nb(
    model_path: Path,
    texts: List[str],
    y_true: Optional[List[int]] = None,
):
    pipe: Pipeline = joblib.load(model_path)
    y_pred = pipe.predict(texts).tolist()
    if y_true is None:
        return y_pred, None, texts
    return y_pred, y_true, texts
