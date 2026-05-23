# !/bin/bash
# ============================================================================
# Quick validation: cross layer × alpha to find the right intervention strength
# 3 layers (l:0, l:16, l:31) × 3 alphas (0.1, 0.15, 0.2) = 9 runs
# ============================================================================
mkdir -p Intervention_exp/cross_validation

echo "=== Cross-validation: MiniCPM26_exp-13B ==="
# python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/minicpm_l0_a01.txt &&
# python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/minicpm_l0_a02.txt &&
# python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/minicpm_l0_a03.txt &&

python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:13  > Intervention_exp/cross_validation/minicpm_l13_a01.txt &&
python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:27  > Intervention_exp/cross_validation/minicpm_l27_a01.txt &&
python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:13 > Intervention_exp/cross_validation/minicpm_l13_a02.txt &&
python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:27 > Intervention_exp/cross_validation/minicpm_l27_a02.txt &&
python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:13  > Intervention_exp/cross_validation/minicpm_l13_a03.txt &&



python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:27  > Intervention_exp/cross_validation/minicpm_l27_a03.txt