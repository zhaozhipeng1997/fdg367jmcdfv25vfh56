# !/bin/bash
# ============================================================================
# Quick validation: cross layer × alpha to find the right intervention strength
# 3 layers (l:0, l:16, l:31) × 3 alphas (0.1, 0.15, 0.2) = 9 runs
# ============================================================================
mkdir -p Intervention_exp/cross_validation

# echo "=== Cross-validation: LLaVA-7B ==="
# python LLaVA7B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/7b_l0_a01.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/7b_l0_a02.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/7b_l0_a03.txt &&

# python LLaVA7B_exp.py --intervention_strength 0.1 --intervention_layer l:16  > Intervention_exp/cross_validation/7b_l16_a01.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.2 --intervention_layer l:16 > Intervention_exp/cross_validation/7b_l16_a02.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.3 --intervention_layer l:16  > Intervention_exp/cross_validation/7b_l16_a03.txt &&

# python LLaVA7B_exp.py --intervention_strength 0.1 --intervention_layer l:31  > Intervention_exp/cross_validation/7b_l31_a01.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/cross_validation/7b_l31_a02.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.3 --intervention_layer l:31  > Intervention_exp/cross_validation/7b_l31_a03.txt &&

echo "=== Cross-validation: LLaVA-13B ==="
python LLaVA13B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/13b_l0_a01.txt &&
python LLaVA13B_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/13b_l0_a02.txt &&
python LLaVA13B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/13b_l0_a03.txt &&

python LLaVA13B_exp.py --intervention_strength 0.1 --intervention_layer l:16  > Intervention_exp/cross_validation/13b_l16_a01.txt &&
python LLaVA13B_exp.py --intervention_strength 0.2 --intervention_layer l:16 > Intervention_exp/cross_validation/13b_l16_a02.txt &&
python LLaVA13B_exp.py --intervention_strength 0.3 --intervention_layer l:16  > Intervention_exp/cross_validation/13b_l16_a03.txt &&

python LLaVA13B_exp.py --intervention_strength 0.1 --intervention_layer l:31  > Intervention_exp/cross_validation/13b_l31_a01.txt &&
python LLaVA13B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/cross_validation/13b_l31_a02.txt &&
python LLaVA13B_exp.py --intervention_strength 0.3 --intervention_layer l:31  > Intervention_exp/cross_validation/13b_l31_a03.txt &&


echo "=== Cross-validation: LLaVANEXT-7B ==="
python LLaVaNeXT7B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/next7b_l0_a01.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/next7b_l0_a02.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/next7b_l0_a03.txt &&

python LLaVaNeXT7B_exp.py --intervention_strength 0.1 --intervention_layer l:16  > Intervention_exp/cross_validation/next7b_l16_a01.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.2 --intervention_layer l:16 > Intervention_exp/cross_validation/next7b_l16_a02.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.3 --intervention_layer l:16  > Intervention_exp/cross_validation/next7b_l16_a03.txt &&

python LLaVaNeXT7B_exp.py --intervention_strength 0.1 --intervention_layer l:31  > Intervention_exp/cross_validation/next7b_l31_a01.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/cross_validation/next7b_l31_a02.txt &&
python LLaVaNeXT7B_exp.py --intervention_strength 0.3 --intervention_layer l:31  > Intervention_exp/cross_validation/next7b_l31_a03.txt &&

echo "=== Cross-validation: LLaVANEXT-13B ==="
python LLaVaNeXT13B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/next13b_l0_a01.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/next13b_l0_a02.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/next13b_l0_a03.txt &&

python LLaVaNeXT13B_exp.py --intervention_strength 0.1 --intervention_layer l:16  > Intervention_exp/cross_validation/next13b_l16_a01.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.2 --intervention_layer l:16 > Intervention_exp/cross_validation/next13b_l16_a02.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.3 --intervention_layer l:16  > Intervention_exp/cross_validation/next13b_l16_a03.txt &&

python LLaVaNeXT13B_exp.py --intervention_strength 0.1 --intervention_layer l:31  > Intervention_exp/cross_validation/next13b_l31_a01.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/cross_validation/next13b_l31_a02.txt &&
python LLaVaNeXT13B_exp.py --intervention_strength 0.3 --intervention_layer l:31  > Intervention_exp/cross_validation/next13b_l31_a03.txt &&

echo "=== Cross-validation done ==="

# ============================================================================
# Original: full α sweep on l:31 for LLaVA-7B (kept for reference)
# ============================================================================
# mkdir -p Intervention_exp/full_sweep

# python LLaVA7B_exp.py --intervention_strength 0.0 --intervention_layer l:31 > Intervention_exp/full_sweep/0.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.1 --intervention_layer l:31 > Intervention_exp/full_sweep/1.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.2 --intervention_layer l:31 > Intervention_exp/full_sweep/2.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.3 --intervention_layer l:31 > Intervention_exp/full_sweep/3.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.4 --intervention_layer l:31 > Intervention_exp/full_sweep/4.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.5 --intervention_layer l:31 > Intervention_exp/full_sweep/5.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.6 --intervention_layer l:31 > Intervention_exp/full_sweep/6.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.7 --intervention_layer l:31 > Intervention_exp/full_sweep/7.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.8 --intervention_layer l:31 > Intervention_exp/full_sweep/8.txt &&
# python LLaVA7B_exp.py --intervention_strength 0.9 --intervention_layer l:31 > Intervention_exp/full_sweep/9.txt &&
# python LLaVA7B_exp.py --intervention_strength 1.0 --intervention_layer l:31 > Intervention_exp/full_sweep/10.txt