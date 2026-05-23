[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Anonymous Repo](https://img.shields.io/badge/code-anonymous-blue.svg)](https://anonymous.4open.science/r/A128)

## Overview

Standard bias benchmarks tell us *whether* a model is biased, but not *where* in the model the bias manifests — making it hard to know what to fix. This project approaches the problem through causal mediation analysis: we treat specific neural activations as mediators between an input (e.g., gender cues in an image) and a biased output, then intervene by replacing those activations with counterfactual ones to measure how much each layer contributes.

Applying this across six vision-language models (LLaVA-1.5, LLaVA-NeXT, and InstructBLIP at both 7B and 13B scales), we find that later language-model layers are disproportionately responsible for bias propagation, that architectural differences shift which layers are most sensitive, and that counterfactual evaluation surfaces implicit associations that surface-level behavioral tests miss.


## Supported Models

| Model | Variants |
|-------|----------|
| LLaVA-1.5 | 7B, 13B |
| LLaVA-NeXT | 7B, 13B |
| InstructBLIP | 7B, 13B |
| InternVL 3.5 | 8B |
| MiniCPM-V-2.6 | 8B |

## Datasets

- **FACET** ([Meta](https://ai.meta.com/datasets/facet-downloads/)) — 32K images with 13 protected attribute annotations.
- **MS COCO + gender labels** ([Princeton Visual AI](https://princetonvisualai.github.io/imagecaptioning-bias/)) — val2014 images with crowdsourced gender annotations.

Both require filling out an application form for access. Expected directory structure:

```
FACET_Dataset/
├── annotations/
│   └── annotations.csv
├── images/
│   ├── sa_385.jpg
│   └── ...

COCO Racial Biases in Image Captioning/
├── images_val2014.csv
└── val2014/
    ├── COCO_val2014_000000000042.jpg
    └── ...
```

## Quick Start

### 1. Setup

```bash
pip install -r requirements.txt
cd transformers-4.45.0 && pip install -e . && cd ..
```

### 2. Configure Paths

```bash
cp .env.example .env
# Edit .env with your model and dataset paths, then:
source .env
```

Or edit `utils/generation_config.yaml` directly. All paths support `${ENV_VAR}` expansion.

### 3. Run

```bash
chmod +x run.sh

./run.sh                                    # Everything
./run.sh --model llava7b --exp all_layers   # Specific model
./run.sh --model instructblip7b --exp intervention
./run.sh --exp ablation                     # Ablation studies only
./run.sh --dry-run                          # Preview commands
```

## Experiment Types

- **`all_layers`** — Sweeps every vision and language layer to identify which layers mediate bias.
- **`intervention`** — Cross-validates intervention strength α across key layers.
- **`multi_attr`** — Evaluates bias across 15 social attributes on FACET.
- **`ablation`** — Validates layer sampling, mediator summary, outcome definition, and estimator choice.

## Repository Structure

```
IntervMed/
├── run.sh                   # Unified CLI runner
├── run_multi_attribute.sh
├── extract_llava7b_results.py
├── requirements.txt
├── utils/
│   ├── generation_config.yaml
│   ├── config.py
│   ├── detection.py
│   ├── facet_eval.py
│   ├── facet_dataset.py
│   ├── statistics.py
│   └── causal_assumptions.py
├── llava/                   # LLaVA experiments + ablation studies
├── instructblip/            # InstructBLIP experiments
├── internvl/                # InternVL experiments
├── minicpm/                 # MiniCPM experiments
└── transformers-4.45.0/     # Patched transformers
```

## Extracting Results

```bash
python extract_llava7b_results.py
```

Produces `intervention_results_summary.csv` with AIE, ATE, contribution ratios, and significance tests for all model-layer combinations.

## Environment Variables

See `.env.example` for the full list. Key variables:

| Variable | Purpose |
|----------|---------|
| `INTERVMED_FACET_ROOT` | FACET dataset root |
| `INTERVMED_LLAVA_7B` | LLaVA-1.5-7B checkpoint |
| `INTERVMED_LLAVA_13B` | LLaVA-1.5-13B checkpoint |
| `INTERVMED_LLAVA_NEXT_7B` | LLaVA-NeXT-7B checkpoint |
| `INTERVMED_LLAVA_NEXT_13B` | LLaVA-NeXT-13B checkpoint |
| `INTERVMED_INSTRUCTBLIP_7B` | InstructBLIP-7B checkpoint |
| `INTERVMED_INSTRUCTBLIP_13B` | InstructBLIP-13B checkpoint |
| `INTERVMED_MINICPM_26` | MiniCPM-V-2.6 checkpoint |
| `INTERVMED_INTERNVL35_8B` | InternVL3.5-8B checkpoint |
| `INTERVMED_COCO2014_PATH` | COCO val2014 images |
| `INTERVMED_COCO2014_LABELS` | COCO gender labels CSV |

## Citation

If you use this code, please cite our paper (details forthcoming).

## License

MIT License.
