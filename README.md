# TNEWS 文本分类

数据预处理 + 4类模型（NB/TextCNN/BERT/Prompt API）+ 统一评测指标 + TensorBoard。

## 1. 安装

### 1.1 使用 pip

建议使用虚拟环境，然后：

```bash
pip install -r requirements.txt
```

## 2. 快速开始

### 2.1 朴素贝叶斯（字符 n-gram）

```bash
python run.py --model nb --vectorizer char --ngram_max 4 --run_name nb_char4 --seed 2025
```

### 2.2 TextCNN（字符级）

```bash
python run.py --model textcnn --max_len 128 --embed_dim 200 --num_epochs 20 --batch_size 64 --lr 1e-3 --run_name textcnn_char --seed 2025
```

TensorBoard：

```bash
tensorboard --logdir runs
```

### 2.3 BERT（bert-base-chinese）

```bash
python run.py --model bert  --max_len 128 --num_epochs 3 --batch_size 16 --lr 2e-5 --run_name bert_base --seed 2025
```

### 2.4 Prompt + API（可选）

需要 Qubrid 接口（OpenAI chat/completions 兼容返回结构）：

```bash
export QUBRID_API_KEY=xxx
export QUBRID_URL=https://platform.qubrid.com/api/v1/qubridai/chat/completions
export QUBRID_MODEL=deepseek-ai/deepseek-r1-distill-llama-70b

# 可选参数（有默认值）
export QUBRID_TEMPERATURE=0.3
export QUBRID_TOP_P=1
export QUBRID_MAX_TOKENS=10000
export QUBRID_TIMEOUT=120
```

等价的原生调用示例：

```python
import requests

url = "https://platform.qubrid.com/api/v1/qubridai/chat/completions"
headers = {
	"Content-Type": "application/json",
	"Authorization": "Bearer YOUR_API_KEY",
}
data = {
	"model": "deepseek-ai/deepseek-r1-distill-llama-70b",
	"messages": [
		{"role": "user", "content": "Hello, how are you?"}
	],
	"temperature": 0.3,
	"max_tokens": 10000,
	"top_p": 1,
}

response = requests.post(url, headers=headers, json=data, timeout=120)
response.raise_for_status()
print(response.json())
```

运行：

```bash
python run.py --model prompt --run_name prompt_api
```

说明：该接口返回为 SSE（流式）格式，项目已在 [src/tnews/llm/prompt_api.py](src/tnews/llm/prompt_api.py) 中使用 `iter_lines()` 进行解析，并且会从模型输出中提取“最后一个合法的三位数字 label”，因此即使模型输出了 `<think>...</think>` 也不会影响最终预测。

## 3. 输出

每次运行会在 `outputs/<run_name>/` 下生成：

- `metrics_val.json` / `metrics_test.json`（含 accuracy/precision/recall/F1 + confusion matrix）
- `errors_val.jsonl` / `errors_test.jsonl`（错误样例与预测信息）

深度学习模型的 TensorBoard 日志在 `runs/<run_name>/`。

## 4. 数据集基本分析

脚本：[data_analysis.py](data_analysis.py)

功能：对 TNEWS 数据集做基础统计分析（样本量、标签分布、句长统计、keywords 非空比例、训练集 Top 字符/词），并生成 Markdown 报告与图表。

运行：

```bash
python data_analysis.py
```

输出目录：`outputs/dataset_analysis/`

- `summary.md`：分析报告
- `len_hist_train.png / len_hist_dev.png / len_hist_test.png`：句长分布
- `label_dist_train.png / label_dist_dev.png`：标签分布（train/dev）

可选参数：

```bash
python data_analysis.py --top_k 30 --max_word_samples 20000
```

## 5. 测试集指标汇总

脚本：[summary.py](summary.py)

功能：自动扫描 `outputs/*/metrics_test.json` 与 `outputs/*/train_time.txt`，把所有模型在测试集上的主要指标汇总成一张表（accuracy / precision_macro / recall_macro / f1_macro / precision_micro / recall_micro / f1_micro + 训练时间）。

运行：

```bash
python summary.py
```

输出文件：

- [outputs/summary_test_metrics.md](outputs/summary_test_metrics.md)
- [outputs/summary_test_metrics.csv](outputs/summary_test_metrics.csv)
