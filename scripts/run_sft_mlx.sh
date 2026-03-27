#!/usr/bin/env bash
# SFT training using mlx-lm with LoRA (primary, Apple Silicon).
#
# Prerequisites:
#   uv pip install 'productsim[sft-mlx]'
#   # OR: pip install mlx-lm
#
# Usage:
#   bash scripts/run_sft_mlx.sh
#   bash scripts/run_sft_mlx.sh --model mlx-community/Llama-3.2-1B-Instruct-4bit --epochs 3

set -euo pipefail

MODEL="${1:-mlx-community/Llama-3.2-1B-Instruct-4bit}"
EPOCHS="${2:-3}"
BATCH_SIZE="${3:-4}"
LEARNING_RATE="${4:-1e-5}"
DATA_DIR="data/sft"
ADAPTER_DIR="data/models/sft_adapter"

echo "=== SFT Training with mlx-lm ==="
echo "Model: $MODEL"
echo "Data:  $DATA_DIR"
echo "Output: $ADAPTER_DIR"
echo "Epochs: $EPOCHS"
echo ""

# Check data exists
if [ ! -f "$DATA_DIR/train.jsonl" ]; then
    echo "ERROR: Training data not found at $DATA_DIR/train.jsonl"
    echo "Run: uv run python scripts/prepare_sft_data.py"
    exit 1
fi

# Run LoRA fine-tuning
python -m mlx_lm.lora \
    --model "$MODEL" \
    --train \
    --data "$DATA_DIR" \
    --adapter-path "$ADAPTER_DIR" \
    --batch-size "$BATCH_SIZE" \
    --lora-layers 8 \
    --iters "$(python3 -c "
import json
n = sum(1 for _ in open('$DATA_DIR/train.jsonl'))
print(max(100, n * $EPOCHS // $BATCH_SIZE))
")" \
    --learning-rate "$LEARNING_RATE" \
    --val-batches 10 \
    --steps-per-report 25 \
    --steps-per-eval 100 \
    --save-every 200

echo ""
echo "=== Training Complete ==="
echo "Adapter saved to: $ADAPTER_DIR"
echo ""
echo "To use in evaluation:"
echo "  uv run sim eval-all --sft-model $MODEL --sft-adapter $ADAPTER_DIR"
