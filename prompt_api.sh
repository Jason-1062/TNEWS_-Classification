export QUBRID_API_KEY=k_f604270cae77.uWQa9Ab7JhVfDgh9EO4MIQsq2_o7GbTxNHu39jNmSze_DYc-AOEr4A
export QUBRID_URL=https://platform.qubrid.com/api/v1/qubridai/chat/completions
export QUBRID_MODEL=deepseek-ai/deepseek-r1-distill-llama-70b

# 可选参数（有默认值）
export QUBRID_TEMPERATURE=0.3
export QUBRID_TOP_P=1
export QUBRID_MAX_TOKENS=10000
export QUBRID_TIMEOUT=120

python run.py --model prompt --run_name prompt_api