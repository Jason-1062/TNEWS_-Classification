import re


_CONTROL_CHARS = re.compile(r"[\u0000-\u001F\u007F]")
_WHITESPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = _CONTROL_CHARS.sub(" ", text)
    text = _WHITESPACE.sub(" ", text)
    return text.strip()


def tokenize_char(text: str):
    return list(text)


def tokenize_jieba(text: str):
    try:
        import jieba
    except Exception as e:
        raise RuntimeError("tokenizer=jieba 需要安装 jieba") from e
    return [t for t in jieba.lcut(text) if t.strip()]
