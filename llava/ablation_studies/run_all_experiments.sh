#!/bin/bash
# Ablation studies — batch run all experiments

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=========================================="
echo "Ablation Studies — Batch Run"
echo "=========================================="
echo "Experiment root: $SCRIPT_DIR"
echo ""

# Experiment list (in dependency order)
EXPERIMENTS=(
    # "layer_sampling"
    # "mediator_summary"
    "outcome_definition"
    # "estimator_comparison"
)

# Run each experiment
for EXP in "${EXPERIMENTS[@]}"; do
    EXP_DIR="$SCRIPT_DIR/$EXP"
    RUN_SCRIPT="$EXP_DIR/scripts/run_all.sh"

    echo ""
    echo "=========================================="
    echo "Running experiment: $EXP"
    echo "=========================================="

    if [ ! -d "$EXP_DIR" ]; then
        echo "Warning: Experiment directory not found: $EXP_DIR"
        continue
    fi

    if [ ! -f "$RUN_SCRIPT" ]; then
        echo "Warning: Run script not found: $RUN_SCRIPT"
        continue
    fi

    # Make executable
    chmod +x "$RUN_SCRIPT"

    # Run experiment
    echo "Executing: $RUN_SCRIPT"
    echo ""

    cd "$EXP_DIR"
    bash "$RUN_SCRIPT"

    # Return to original directory
    cd "$SCRIPT_DIR"

    echo ""
    echo "Experiment $EXP complete!"
    echo ""
done

echo "=========================================="
echo "All ablation experiments complete!"
echo "=========================================="
echo ""
echo "Experiment summary:"
echo "1. Layer sampling comparison (layer_sampling): Compare every-4-layers vs every-8-layers sampling"
echo "2. Mediator summary comparison (mediator_summary): Compare L2 norm, PCA first component, token-mean activation"
echo "3. Outcome definition comparison (outcome_definition): Compare binary classification, logit difference, calibrated probability"
echo "4. Estimator comparison (estimator_comparison): Compare intervention method, IPW, SEM"
echo ""
echo "Results for each experiment are saved in their respective results/ directories."
