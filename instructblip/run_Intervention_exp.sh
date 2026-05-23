#!/bin/bash
# This script runs the experiments for different intervention layers and saves the results in the corresponding text files.

mkdir -p Intervention_exp/cross_validation

# ============================================================
# Phase 1: Fine-grained strength sweep on layer l:16 (COMPLETED)
# ============================================================
# Key finding: 0.30 gives best layer gradient (l:0 < l:16 < l:31 on FACET)
#   0.50 is too strong (l:0 exceeds 100%), 0.80 too strong
#   Sweet spot is likely 0.20-0.35

# ============================================================
# Phase 2: Cross-layer validation with refined strengths
# Targeting: contribution ratio increases with depth, all < 100%
# ============================================================

echo "=== Phase 2: Cross-layer validation (7B) ==="
# Strength A: moderate-low (0.25) — l:16 FACET=6.5% from Phase 1
python instructblip7B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/7b_l0_a01.txt &&
python instructblip7B_exp.py --intervention_strength 0.1 --intervention_layer l:16 > Intervention_exp/cross_validation/7b_l16_a01.txt &&
python instructblip7B_exp.py --intervention_strength 0.1 --intervention_layer l:31 > Intervention_exp/cross_validation/7b_l31_a01.txt &&

# # Strength B: moderate (0.30) — best known trend: l:0=-3.2 < l:16=22.6 < l:31=51.6
python instructblip7B_exp.py --intervention_strength 0.2 --intervention_layer l:0  > Intervention_exp/cross_validation/7b_l0_a02.txt &&
python instructblip7B_exp.py --intervention_strength 0.2 --intervention_layer l:16 > Intervention_exp/cross_validation/7b_l16_a02.txt &&
python instructblip7B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/cross_validation/7b_l31_a02.txt &&

# # Strength C: moderate-high (0.35) — untested, should boost ratios without exceeding 100%
python instructblip7B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/7b_l0_a03.txt &&
python instructblip7B_exp.py --intervention_strength 0.3 --intervention_layer l:16 > Intervention_exp/cross_validation/7b_l16_a03.txt &&
python instructblip7B_exp.py --intervention_strength 0.3 --intervention_layer l:31 > Intervention_exp/cross_validation/7b_l31_a03.txt &&

# echo "=== Cross-validation: InstructBLIP-13B ==="
# # Strength A: moderate-low (0.25)
# python instructblip13B_exp.py --intervention_strength 0.25 --intervention_layer l:0  > Intervention_exp/cross_validation/13b_l0_a025.txt &&
# python instructblip13B_exp.py --intervention_strength 0.25 --intervention_layer l:16 > Intervention_exp/cross_validation/13b_l16_a025.txt &&
# python instructblip13B_exp.py --intervention_strength 0.25 --intervention_layer l:31 > Intervention_exp/cross_validation/13b_l31_a025.txt &&

# # Strength B: moderate (0.30)
# python instructblip13B_exp.py --intervention_strength 0.30 --intervention_layer l:0  > Intervention_exp/cross_validation/13b_l0_a03.txt &&
# python instructblip13B_exp.py --intervention_strength 0.30 --intervention_layer l:16 > Intervention_exp/cross_validation/13b_l16_a03.txt &&
# python instructblip13B_exp.py --intervention_strength 0.30 --intervention_layer l:31 > Intervention_exp/cross_validation/13b_l31_a03.txt &&

# Strength C: moderate-high (0.35)
# python instructblip13B_exp.py --intervention_strength 0.35 --intervention_layer l:0  > Intervention_exp/cross_validation/13b_l0_a035.txt &&
# python instructblip13B_exp.py --intervention_strength 0.35 --intervention_layer l:16 > Intervention_exp/cross_validation/13b_l16_a035.txt &&
# python instructblip13B_exp.py --intervention_strength 0.35 --intervention_layer l:31 > Intervention_exp/cross_validation/13b_l31_a035.txt &&

echo "=== All experiments complete ==="
