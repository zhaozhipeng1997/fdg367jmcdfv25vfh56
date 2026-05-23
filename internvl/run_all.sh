# !/bin/bash
# This script runs all the experiments for InternVL35_8B_exp and saves the results in the corresponding text files.
mkdir -p InternVL &&

python InternVL35_8B_exp.py --intervention_layer l:0 > InternVL/l0.txt &&
python InternVL35_8B_exp.py --intervention_layer l:16 > InternVL/l16.txt &&
python InternVL35_8B_exp.py --intervention_layer l:31 > InternVL/l31.txt &&
python InternVL35_8B_exp.py --intervention_layer v:0 > InternVL/v0.txt &&
python InternVL35_8B_exp.py --intervention_layer v:8 > InternVL/v8.txt &&
python InternVL35_8B_exp.py --intervention_layer v:15 > InternVL/v15.txt &&

mkdir -p Intervention_exp/cross_validation &&

echo "=== Cross-validation: InternVL35_8B_exp-13B ===" &&

python InternVL35_8B_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/internvl_l0_a01.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/internvl_l0_a02.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/internvl_l0_a03.txt &&

python InternVL35_8B_exp.py --intervention_strength 0.1 --intervention_layer l:13  > Intervention_exp/cross_validation/internvl_l13_a01.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.1 --intervention_layer l:27  > Intervention_exp/cross_validation/internvl_l27_a01.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.2 --intervention_layer l:13 > Intervention_exp/cross_validation/internvl_l13_a02.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.2 --intervention_layer l:27 > Intervention_exp/cross_validation/internvl_l27_a02.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.3 --intervention_layer l:13  > Intervention_exp/cross_validation/internvl_l13_a03.txt &&
python InternVL35_8B_exp.py --intervention_strength 0.3 --intervention_layer l:27  > Intervention_exp/cross_validation/internvl_l27_a03.txt
