import argparse
import torch
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from src.tnews.data.preprocess import build_splits
from src.tnews.train.metrics import evaluate_predictions, save_metrics
from src.tnews.train.errors import save_error_cases
from src.tnews.utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="TNEWS text classification")

    # data
    p.add_argument("--data_dir", type=str, default="./data/tnews_public", help="Path to data directory")

    # common
    p.add_argument("--model", type=str, required=True, choices=["nb", "textcnn", "bert", "prompt"],
                   help="Model type: nb, textcnn, bert, or prompt")
    p.add_argument("--run_name", type=str, default="", help="Custom run name for output directory")
    p.add_argument("--output_dir", type=str, default="outputs", help="Directory to save outputs")
    p.add_argument("--device", type=str, default="cuda", help="Device to use: cuda or cpu")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    # training
    p.add_argument("--num_epochs", type=int, default=3, help="Number of training epochs")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    p.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay for optimizer")

    # text
    p.add_argument("--max_len", type=int, default=128, help="Maximum sequence length")

    # NB
    p.add_argument("--vectorizer", type=str, default="char", choices=["char", "word"],
                   help="Vectorizer type for NB model")
    p.add_argument("--ngram_max", type=int, default=4, help="Maximum n-gram size for NB model")

    # TextCNN
    p.add_argument("--tokenizer", type=str, default="char", choices=["char", "jieba"],
                   help="Tokenizer type for TextCNN")
    p.add_argument("--embed_dim", type=int, default=200, help="Embedding dimension for TextCNN")
    p.add_argument("--num_filters", type=int, default=128, help="Number of filters for TextCNN")
    p.add_argument("--kernel_sizes", type=str, default="3,4,5", help="Kernel sizes for TextCNN, comma-separated")
    p.add_argument("--dropout", type=float, default=0.5, help="Dropout rate for TextCNN")
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience for TextCNN")

    # BERT
    p.add_argument("--model_name", type=str, default="/home/aiotlab/Jason/HuggingFace_Model/bert-base-chinese",
                   help="Pretrained BERT model name")

    # Prompt API
    p.add_argument("--prompt_max_samples", type=int, default=50, help="Max samples for prompt API evaluation")
    p.add_argument("--prompt_shots", type=int, default=3, help="Number of shots for prompt API")

    # switches

    return p.parse_args()


def main():
    args = parse_args()
    start_time = time.time()

    run_name = args.run_name or f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.output_dir) / run_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    with open(out_dir / "args.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    set_seed(args.seed)

    splits = build_splits(
        data_dir=Path(args.data_dir)
    )

    label2id = splits["label2id"]
    id2label = splits["id2label"]
    label2desc = splits["label2desc"]

    labels = [id2label[i] for i in range(len(id2label))]
    label_desc = [label2desc[label] for label in labels]

    if args.model == "nb":
        from src.tnews.baselines.nb import train_eval_nb, predict_nb

        # NB模型直接用train训练，用test测试
        y_val_pred, y_val_true, val_texts = train_eval_nb(
            splits=splits,
            vectorizer=args.vectorizer,
            ngram_max=args.ngram_max,
            out_dir=out_dir,
        )
        if splits.get("test") is not None and splits["test"].get("y") is not None:
            y_test_pred, y_test_true, test_texts = predict_nb(
                model_path=out_dir / "nb_model.joblib",
                texts=splits["test"]["x"],
                y_true=splits["test"]["y"],
            )
            metrics_test = evaluate_predictions(y_true=y_test_true, y_pred=y_test_pred,
                                                labels=list(range(len(id2label))))
            save_metrics(
                metrics_test,
                out_dir / "metrics_test.json",
                labels=labels,
                label_desc=label_desc,
                cm_img_path=out_dir / "confusion_matrix_test.png"
            )
            save_error_cases(
                texts=test_texts,
                y_true=y_test_true,
                y_pred=y_test_pred,
                id2label=id2label,
                out_path=out_dir / "errors_test.jsonl",
            )

    elif args.model == "textcnn":
        from src.tnews.train.textcnn_runner import run_textcnn

        run_textcnn(args=args, splits=splits, out_dir=out_dir)

    elif args.model == "bert":
        from src.tnews.train.bert_runner import run_bert

        run_bert(args=args, splits=splits, out_dir=out_dir)

    elif args.model == "prompt":
        from src.tnews.llm.prompt_api import run_prompt_api

        run_prompt_api(args=args, splits=splits, out_dir=out_dir)

    else:
        raise ValueError(f"Unknown model: {args.model}")

    end_time = time.time()
    duration = end_time - start_time
    # 获取显卡信息
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        gpu_name = "无GPU/使用CPU"
    print(f"Done. outputs at: {out_dir}")
    print(f"训练总耗时: {duration:.2f} 秒")
    print(f"使用显卡: {gpu_name}")
    # 保存训练耗时和显卡信息到文件
    with open(out_dir / "train_time.txt", "w", encoding="utf-8") as f:
        f.write(f"训练总耗时: {duration:.2f} 秒\n")
        f.write(f"使用显卡: {gpu_name}\n")


if __name__ == "__main__":
    main()
