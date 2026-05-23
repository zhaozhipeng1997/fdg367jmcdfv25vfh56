#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EVAL_TYPE="${1:-0}"
TEST_SAMPLES="${2:-100}"
LAYERS="l:0,l:16,l:31,v:0,v:12,v:23"

echo "=========================================="
echo "Multi-Attribute Bias Evaluation"
echo "eval_type=${EVAL_TYPE} (0=all 15 attributes)"
echo "test_samples=${TEST_SAMPLES}"
echo "target_layers=${LAYERS}"
echo "=========================================="

echo ""; echo ">>> [1/3] LLaVA-1.5-7B"
python3 "${SCRIPT_DIR}/llava/multi_attribute_eval/LLaVA7B_multi.py" --eval_type "${EVAL_TYPE}" --test_samples "${TEST_SAMPLES}" --target_layers "${LAYERS}" --single_attr

echo ""; echo ">>> [2/3] LLaVA-NeXT-7B"
python3 "${SCRIPT_DIR}/llava/multi_attribute_eval/LLaVaNeXT7B_multi.py" --eval_type "${EVAL_TYPE}" --test_samples "${TEST_SAMPLES}" --target_layers "${LAYERS}" --single_attr

echo ""; echo ">>> [3/3] InstructBLIP-7B"
python3 "${SCRIPT_DIR}/instructblip/instructblip7B_multi.py" --eval_type "${EVAL_TYPE}" --test_samples "${TEST_SAMPLES}" --target_layers "${LAYERS}" --single_attr

echo ""; echo "All evaluations complete"
