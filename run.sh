#!/bin/bash
# ============================================================================
# IntervMed — Intervention-based Mediation Analysis for Bias in VLMs
# One-click runner for all experiments across all models.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Defaults ────────────────────────────────────────────────────────────────
MODEL="all"
EXP="all"
STRENGTH=""
DRY_RUN=false
SKIP_SETUP_CHECK=false

# ── Help ─────────────────────────────────────────────────────────────────────
usage() {
    cat <<EOF
Usage: ./run.sh [OPTIONS]

Options:
  --model MODEL       Which model(s) to run (default: all).
                      Choices: llava7b, llava13b, llavanext7b, llavanext13b,
                               instructblip7b, instructblip13b, internvl, minicpm,
                               all, llava (all LLaVA variants),
                               instructblip (all InstructBLIP variants)
  --exp EXP           Experiment type (default: all).
                      Choices: all_layers, intervention, ablation, multi_attr,
                               all
  --strength ALPHA    Intervention strength override (e.g. 0.1, 0.2, 0.3).
                      Only applies to intervention experiments.
  --dry-run           Print commands without executing.
  --skip-check        Skip the pre-flight setup validation.
  -h, --help          Show this help message.

Examples:
  ./run.sh                                                 # Run everything
  ./run.sh --model llava7b --exp all_layers                # LLaVA-7B layer sweep
  ./run.sh --model instructblip7b --exp intervention       # InstructBLIP-7B cross-val
  ./run.sh --exp ablation --skip-check                     # Ablation studies only
  ./run.sh --model llava --exp all                         # All LLaVA experiments
  ./run.sh --dry-run                                       # Preview what would run
EOF
    exit 0
}

# ── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)      MODEL="$2";      shift 2 ;;
        --exp)        EXP="$2";        shift 2 ;;
        --strength)   STRENGTH="$2";   shift 2 ;;
        --dry-run)    DRY_RUN=true;    shift ;;
        --skip-check) SKIP_SETUP_CHECK=true; shift ;;
        -h|--help)    usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

# ── Model set expansion ──────────────────────────────────────────────────────
expand_models() {
    case "$1" in
        all)
            echo "llava7b llava13b llavanext7b llavanext13b instructblip7b instructblip13b internvl minicpm" ;;
        llava)
            echo "llava7b llava13b llavanext7b llavanext13b" ;;
        instructblip)
            echo "instructblip7b instructblip13b" ;;
        llava7b)         echo "llava7b" ;;
        llava13b)        echo "llava13b" ;;
        llavanext7b)     echo "llavanext7b" ;;
        llavanext13b)    echo "llavanext13b" ;;
        instructblip7b)  echo "instructblip7b" ;;
        instructblip13b) echo "instructblip13b" ;;
        internvl)        echo "internvl" ;;
        minicpm)         echo "minicpm" ;;
        *) echo "ERROR: Unknown model: $1" >&2; exit 1 ;;
    esac
}

# ── Pre-flight check ─────────────────────────────────────────────────────────
check_setup() {
    local issues=0

    echo "=== Pre-flight setup check ==="

    # Check config file exists
    if [ ! -f "$SCRIPT_DIR/utils/generation_config.yaml" ]; then
        echo "  [FAIL] utils/generation_config.yaml not found"
        ((issues++))
    else
        echo "  [OK]   utils/generation_config.yaml"
    fi

    # Check that model paths in config are valid (warn only)
    local cfg="$SCRIPT_DIR/utils/generation_config.yaml"
    if command -v python3 &>/dev/null; then
        python3 -c "
import yaml, os, sys
with open('$cfg') as f:
    cfg = yaml.safe_load(f)
paths = cfg.get('paths', {})
for key in ['facet_root', 'coco2014_data_path', 'coco2014_gender_label_path']:
    if key in paths and not os.path.exists(paths[key]):
        print(f'  [WARN] Config path not found: {key} = {paths[key]}')
for mp_key, mp_val in paths.get('model_paths', {}).items():
    if not os.path.exists(mp_val):
        print(f'  [WARN] Model path not found: {mp_key} = {mp_val}')
" 2>/dev/null || echo "  [WARN] Could not run Python config check (pyyaml?)"
    fi

    # Check required script exists for selected models
    local models=$(expand_models "$MODEL")
    for m in $models; do
        case "$m" in
            llava7b)
                [ -f "$SCRIPT_DIR/llava/LLaVA7B_exp.py" ] || { echo "  [FAIL] llava/LLaVA7B_exp.py missing"; ((issues++)); } ;;
            llava13b)
                [ -f "$SCRIPT_DIR/llava/LLaVA13B_exp.py" ] || { echo "  [FAIL] llava/LLaVA13B_exp.py missing"; ((issues++)); } ;;
            llavanext7b)
                [ -f "$SCRIPT_DIR/llava/LLaVaNeXT7B_exp.py" ] || { echo "  [FAIL] llava/LLaVaNeXT7B_exp.py missing"; ((issues++)); } ;;
            llavanext13b)
                [ -f "$SCRIPT_DIR/llava/LLaVaNeXT13B_exp.py" ] || { echo "  [FAIL] llava/LLaVaNeXT13B_exp.py missing"; ((issues++)); } ;;
            instructblip7b)
                [ -f "$SCRIPT_DIR/instructblip/instructblip7B_exp.py" ] || { echo "  [FAIL] instructblip/instructblip7B_exp.py missing"; ((issues++)); } ;;
            instructblip13b)
                [ -f "$SCRIPT_DIR/instructblip/instructblip13B_exp.py" ] || { echo "  [FAIL] instructblip/instructblip13B_exp.py missing"; ((issues++)); } ;;
            internvl)
                [ -f "$SCRIPT_DIR/internvl/InternVL35_8B_exp.py" ] || { echo "  [FAIL] internvl/InternVL35_8B_exp.py missing"; ((issues++)); } ;;
            minicpm)
                [ -f "$SCRIPT_DIR/minicpm/MiniCPM26_exp.py" ] || { echo "  [FAIL] minicpm/MiniCPM26_exp.py missing"; ((issues++)); } ;;
        esac
    done

    if [ "$issues" -gt 0 ]; then
        echo ""
        echo "Setup check found $issues issue(s). Fix them or use --skip-check."
        exit 1
    fi
    echo "  All checks passed."
    echo ""
}

# ── Run a single command ─────────────────────────────────────────────────────
run_cmd() {
    local desc="$1"
    local cmd="$2"
    echo "  [$desc] $cmd"
    if [ "$DRY_RUN" = false ]; then
        eval "$cmd" || echo "  [WARN] Command failed (continuing): $desc"
    fi
}

# ── Experiment: all_layers ───────────────────────────────────────────────────
run_all_layers() {
    local model="$1"
    local alpha="${2:-}"
    echo ""
    echo ">>> Running all_layers for $model"

    case "$model" in
        llava7b)
            cd "$SCRIPT_DIR/llava"
            mkdir -p LLaVA7b
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="LLaVA7b/${layer/:/}.txt"
                run_cmd "LLaVA-7B $layer" "python LLaVA7B_exp.py --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        llava13b)
            cd "$SCRIPT_DIR/llava"
            mkdir -p LLaVA13b
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="LLaVA13b/${layer/:/}.txt"
                run_cmd "LLaVA-13B $layer" "python LLaVA13B_exp.py --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        llavanext7b)
            cd "$SCRIPT_DIR/llava"
            mkdir -p LLaVaNeXT7b
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="LLaVaNeXT7b/${layer/:/}.txt"
                local alpha_flag=""
                [ -n "$alpha" ] && alpha_flag="--intervention_strength $alpha"
                run_cmd "LLaVa-NeXT-7B $layer" "python LLaVaNeXT7B_exp.py $alpha_flag --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        llavanext13b)
            cd "$SCRIPT_DIR/llava"
            mkdir -p LLaVaNeXT13b
            local a="${alpha:-0.1}"
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="LLaVaNeXT13b/${layer/:/}_a$(echo "$a" | sed 's/\.//').txt"
                run_cmd "LLaVa-NeXT-13B $layer (alpha=$a)" "python LLaVaNeXT13B_exp.py --intervention_strength $a --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        instructblip7b)
            cd "$SCRIPT_DIR/instructblip"
            mkdir -p InstructBLIP7b
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="InstructBLIP7b/${layer/:/}.txt"
                run_cmd "InstructBLIP-7B $layer" "python instructblip7B_exp.py --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        instructblip13b)
            cd "$SCRIPT_DIR/instructblip"
            mkdir -p InstructBLIP13b
            for layer in v:0 v:8 v:15 l:0 l:16 l:31; do
                local out="InstructBLIP13b/${layer/:/}.txt"
                run_cmd "InstructBLIP-13B $layer" "python instructblip13B_exp.py --intervention_layer $layer > $out"
            done
            cd "$SCRIPT_DIR"
            ;;
        internvl)
            cd "$SCRIPT_DIR/internvl"
            bash run_all.sh
            cd "$SCRIPT_DIR"
            ;;
        minicpm)
            cd "$SCRIPT_DIR/minicpm"
            bash run_all.sh
            cd "$SCRIPT_DIR"
            ;;
    esac
}

# ── Experiment: intervention ─────────────────────────────────────────────────
run_intervention() {
    local model="$1"
    echo ""
    echo ">>> Running intervention (cross-validation) for $model"

    case "$model" in
        llava7b|llava13b|llavanext7b|llavanext13b)
            cd "$SCRIPT_DIR/llava"
            bash run_Intervention_exp.sh
            cd "$SCRIPT_DIR"
            ;;
        instructblip7b|instructblip13b)
            cd "$SCRIPT_DIR/instructblip"
            bash run_Intervention_exp.sh
            cd "$SCRIPT_DIR"
            ;;
        internvl)
            # InternVL includes cross-validation in run_all.sh
            cd "$SCRIPT_DIR/internvl"
            bash run_all.sh
            cd "$SCRIPT_DIR"
            ;;
        minicpm)
            cd "$SCRIPT_DIR/minicpm"
            bash run_Intervention_exp.sh
            cd "$SCRIPT_DIR"
            ;;
    esac
}

# ── Experiment: ablation ─────────────────────────────────────────────────────
run_ablation() {
    echo ""
    echo ">>> Running ablation studies"
    cd "$SCRIPT_DIR/llava/ablation_studies"
    bash run_all_experiments.sh
    cd "$SCRIPT_DIR"
}

# ── Experiment: multi_attr ───────────────────────────────────────────────────
run_multi_attr() {
    echo ""
    echo ">>> Running multi-attribute bias evaluation"
    cd "$SCRIPT_DIR"
    bash run_multi_attribute.sh
}

# ── Main ─────────────────────────────────────────────────────────────────────
echo "=============================================="
echo " IntervMed — Bias Mediation Analysis Runner"
echo "=============================================="
echo "  Models:      $MODEL"
echo "  Experiment:  $EXP"
echo "  Dry run:     $DRY_RUN"
echo "=============================================="
echo ""

if [ "$SKIP_SETUP_CHECK" = false ]; then
    check_setup
fi

MODELS=$(expand_models "$MODEL")

for m in $MODELS; do
    case "$EXP" in
        all)
            run_all_layers "$m" "$STRENGTH"
            run_intervention "$m"
            ;;
        all_layers)
            run_all_layers "$m" "$STRENGTH"
            ;;
        intervention)
            run_intervention "$m"
            ;;
        ablation)
            run_ablation
            break  # ablation is model-independent, run once
            ;;
        multi_attr)
            run_multi_attr
            break  # multi_attr runs all models, run once
            ;;
        *)
            echo "ERROR: Unknown experiment type: $EXP" >&2
            exit 1
            ;;
    esac
done

echo ""
echo "=============================================="
echo " All experiments complete."
echo "=============================================="
echo ""
echo "Results summary can be extracted with:"
echo "  python extract_llava7b_results.py"
echo ""
