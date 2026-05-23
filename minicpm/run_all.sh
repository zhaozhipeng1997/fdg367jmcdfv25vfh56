# !/bin/bash
# This script runs all the experiments for MiniCPM26_exp and saves the results in the corresponding text files.
mkdir -p MiniCPM &&

python MiniCPM26_exp.py --intervention_layer l:0 > MiniCPM/l0.txt &&
python MiniCPM26_exp.py --intervention_layer l:13 > MiniCPM/l13.txt &&
python MiniCPM26_exp.py --intervention_layer l:27 > MiniCPM/l27.txt &&
python MiniCPM26_exp.py --intervention_layer v:0 > MiniCPM/v0.txt &&
python MiniCPM26_exp.py --intervention_layer v:8 > MiniCPM/v8.txt &&
python MiniCPM26_exp.py --intervention_layer v:15 > MiniCPM/v15.txt &&

mkdir -p Intervention_exp/cross_validation &&

echo "=== Cross-validation: MiniCPM26_exp-13B ===" &&

python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:0  > Intervention_exp/cross_validation/minicpm_l0_a01.txt &&
python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:0 > Intervention_exp/cross_validation/minicpm_l0_a02.txt &&
python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:0  > Intervention_exp/cross_validation/minicpm_l0_a03.txt &&

python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:13  > Intervention_exp/cross_validation/minicpm_l13_a01.txt &&
python MiniCPM26_exp.py --intervention_strength 0.1 --intervention_layer l:27  > Intervention_exp/cross_validation/minicpm_l27_a01.txt &&
python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:13 > Intervention_exp/cross_validation/minicpm_l13_a02.txt &&
python MiniCPM26_exp.py --intervention_strength 0.2 --intervention_layer l:27 > Intervention_exp/cross_validation/minicpm_l27_a02.txt &&
python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:13  > Intervention_exp/cross_validation/minicpm_l13_a03.txt &&
python MiniCPM26_exp.py --intervention_strength 0.3 --intervention_layer l:27  > Intervention_exp/cross_validation/minicpm_l27_a03.txt
