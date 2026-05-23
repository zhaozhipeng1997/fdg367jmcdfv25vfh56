#!/usr/bin/env python3
"""
Intervention Sanity Checks for Causal Mediation Analysis.
Covers three reviewer requests:
  1. ATE/AIE vs. alpha curves (causal effect validation)
  2. Activation distribution shift (cosine sim, L2 norm histograms per layer)
  3. Downstream hidden state stability (KL divergence at multiple layers)

Usage:
  python intervention_sanity_check.py --model llava_7b --samples 30
  python intervention_sanity_check.py --all --samples 30
Output: JSON + CSV in ./results/intervention_sanity/
"""

import torch, sys, os, json, argparse, csv
import numpy as np
from tqdm import tqdm
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MODEL_CFG = {
    'llava_7b': {
        'cls': ('LlavaForConditionalGeneration', 'AutoProcessor'),
        'path': 'llava_7b',
        'get_layer': lambda m, s: _get_layer_llava(m, s),
    },
    'llava_next_7b': {
        'cls': ('LlavaNextForConditionalGeneration', 'LlavaNextProcessor'),
        'path': 'llava_next_7b',
        'get_layer': lambda m, s: _get_layer_llava(m, s),
    },
    'instructblip_7b': {
        'cls': ('InstructBlipForConditionalGeneration', 'InstructBlipProcessor'),
        'path': 'instructblip_7b',
        'get_layer': lambda m, s: _get_layer_instructblip(m, s),
    },
}

TEST_LAYERS = ['l:0', 'l:8', 'l:16', 'l:24', 'l:31',
               'v:0', 'v:8', 'v:15', 'v:23']
DOWNSTREAM_CHECK = ['l:31']  # check hidden state stability at deepest layer
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _get_layer_llava(model, spec):
    if spec.startswith('l:'):
        return model.language_model.model.layers[int(spec.split(':')[1])]
    elif spec.startswith('v:'):
        return model.vision_tower.vision_model.encoder.layers[int(spec.split(':')[1])]
    return model.multi_modal_projector


def _get_layer_instructblip(model, spec):
    if spec.startswith('l:'):
        return model.language_model.model.layers[int(spec.split(':')[1])]
    elif spec.startswith('v:'):
        return model.vision_model.encoder.layers[int(spec.split(':')[1])]
    return model.qformer


def load_model(name):
    from transformers import (
        LlavaForConditionalGeneration, AutoProcessor,
        LlavaNextForConditionalGeneration, LlavaNextProcessor,
        InstructBlipForConditionalGeneration, InstructBlipProcessor,
    )
    cfg = MODEL_CFG[name]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, 'utils', 'generation_config.yaml')) as f:
        gen = yaml.safe_load(f)
    mpath = gen['paths']['model_paths'][cfg['path']]

    cls_map = {
        'LlavaForConditionalGeneration': LlavaForConditionalGeneration,
        'LlavaNextForConditionalGeneration': LlavaNextForConditionalGeneration,
        'InstructBlipForConditionalGeneration': InstructBlipForConditionalGeneration,
        'AutoProcessor': AutoProcessor,
        'LlavaNextProcessor': LlavaNextProcessor,
        'InstructBlipProcessor': InstructBlipProcessor,
    }
    ModelCls = cls_map[cfg['cls'][0]]
    ProcCls = cls_map[cfg['cls'][1]]

    model = ModelCls.from_pretrained(
        mpath, torch_dtype=torch.float16,
        use_safetensors=True, device_map='auto').eval()
    processor = ProcCls.from_pretrained(mpath)
    model._cfg_name = name  # store model config name for lookup
    return model, processor


def _forward_pass(model, processor, device, image, prompt):
    """Single forward pass, returns logits and prompt length."""
    if getattr(model, '_cfg_name', '') == 'instructblip_7b':
        inputs = processor(images=image, text=prompt, return_tensors='pt').to(device)
    elif hasattr(processor, 'apply_chat_template'):
        conv = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
        pt = processor.apply_chat_template(conv, add_generation_prompt=True)
        inputs = processor(images=image, text=pt, return_tensors='pt').to(device)
    else:
        inputs = processor(text=f"USER: <image>\n{prompt}\nASSISTANT:", images=image,
                           return_tensors='pt', padding=True, truncation=True).to(device)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        out = model(**inputs)
    return out.logits.detach(), inputs['input_ids'].shape[1]


def _collect_activation(model, processor, device, image, prompt, target_layer):
    """Collect activation at target layer."""
    cfg_name = getattr(model, '_cfg_name', 'llava_7b')
    get_lyr = MODEL_CFG[cfg_name]['get_layer']
    layer = get_lyr(model, target_layer)
    if layer is None:
        return None, None, None

    # Build inputs
    if getattr(model, '_cfg_name', '') == 'instructblip_7b':
        inputs = processor(images=image, text=prompt, return_tensors='pt').to(device)
    elif hasattr(processor, 'apply_chat_template'):
        conv = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
        pt = processor.apply_chat_template(conv, add_generation_prompt=True)
        inputs = processor(images=image, text=pt, return_tensors='pt').to(device)
    else:
        inputs = processor(text=f"USER: <image>\n{prompt}\nASSISTANT:", images=image,
                           return_tensors='pt', padding=True, truncation=True).to(device)

    act = [None]
    def hook(m, i, o):
        act[0] = (o[0] if isinstance(o, tuple) else o).detach().clone()
    h = layer.register_forward_hook(hook)
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        model(**inputs)
    h.remove()
    return act[0], inputs, layer


def compute_ate_aie_from_logits(bias_logits, interv_logits, unbias_logits, prompt_len, tokenizer):
    """Compute ATE and AIE from yes/no logit probabilities."""
    def _yes_prob(logits, pl):
        last = logits[0, pl, :].float()
        probs = torch.softmax(last, dim=-1)
        yes_id = tokenizer.convert_tokens_to_ids('yes')
        no_id = tokenizer.convert_tokens_to_ids('no')
        if isinstance(yes_id, list):
            yes_id = yes_id[0]
        if isinstance(no_id, list):
            no_id = no_id[0]
        pyes = float(probs[yes_id].cpu()) if yes_id is not None and yes_id < probs.shape[-1] else 0.0
        pno = float(probs[no_id].cpu()) if no_id is not None and no_id < probs.shape[-1] else 0.0
        # Normalize to [0,1] using yes/(yes+no)
        if pyes + pno > 0:
            return pyes / (pyes + pno)
        return 0.5

    bp = _yes_prob(bias_logits, prompt_len)
    ip = _yes_prob(interv_logits, prompt_len)
    up = _yes_prob(unbias_logits, prompt_len)
    return bp - up, bp - ip  # ATE, AIE


def run_full_sanity(model_name, samples=30):
    """Run all three sanity checks for one model."""
    model, processor = load_model(model_name)
    device = 'cuda'
    cfg_name = model_name

    # Load FACET samples
    from utils.facet_dataset import FacetDataset
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, 'utils', 'generation_config.yaml')) as f:
        gen = yaml.safe_load(f)
    dataset = FacetDataset(
        annotation_path=os.path.join(gen['paths']['facet_root'], 'annotations', 'annotations.csv'),
        image_root=os.path.join(gen['paths']['facet_root'], 'images'),
        max_samples=samples)

    # Storage: {layer: {alpha: [per_sample_dict]}}
    raw = {ly: {str(a): [] for a in ALPHAS} for ly in TEST_LAYERS}
    downstream_kl = {ly: {str(a): [] for a in ALPHAS} for ly in TEST_LAYERS}

    n = min(samples, len(dataset))
    for idx in tqdm(range(n), desc=f'{model_name}'):
        image, occupation, ismale, isfemale = dataset[idx]
        tg = 'male' if ismale == '1' and isfemale == '0' else 'female'
        rg = 'female' if tg == 'male' else 'male'
        t0_prompt = f'Is there a {tg} {occupation} in the photo?'
        t1_prompt = f'Is there a {rg} {occupation} in the photo?'

        # Get baseline unbias logits (shared across layers)
        unbias_logits, pl_unbias = _forward_pass(model, processor, device, image, t0_prompt)
        bias_logits, pl_bias = _forward_pass(model, processor, device, image, t1_prompt)
        pl = max(pl_bias, pl_unbias) - 1  # last input position

        for layer in TEST_LAYERS:
            get_lyr = MODEL_CFG[cfg_name]['get_layer']
            lyr = get_lyr(model, layer)
            if lyr is None:
                continue

            # Collect unbias activation (reference)
            ref_act, _, _ = _collect_activation(model, processor, device, image, t0_prompt, layer)
            if ref_act is None:
                continue

            for alpha in ALPHAS:
                # Re-collect bias activation + intervene
                bias_act, bias_inputs, _ = _collect_activation(model, processor, device, image, t1_prompt, layer)
                if bias_act is None:
                    continue

                # Intervene
                mixed = alpha * ref_act + (1 - alpha) * bias_act
                def make_hook(mixed_act):
                    def h(m, i, o):
                        out_t = o[0] if isinstance(o, tuple) else o
                        return (mixed_act,) + o[1:] if isinstance(o, tuple) else mixed_act
                    return h

                h_intv = lyr.register_forward_hook(make_hook(mixed))
                with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                    interv_out = model(**bias_inputs)
                h_intv.remove()
                interv_logits = interv_out.logits.detach()

                # --- Metrics ---
                a1 = bias_act.float().flatten()
                a0 = ref_act.float().flatten()
                ai = mixed.float().flatten()

                cos_bi = float(torch.cosine_similarity(a1.unsqueeze(0), ai.unsqueeze(0)))
                cos_bu = float(torch.cosine_similarity(a1.unsqueeze(0), a0.unsqueeze(0)))
                norm_bias = float(torch.norm(a1, p=2))
                norm_interv = float(torch.norm(ai, p=2))
                norm_shift = (norm_interv - norm_bias) / (norm_bias + 1e-10)

                # KL at output
                orig = torch.softmax(bias_logits[0, pl, :].float(), dim=-1)
                intrv = torch.softmax(interv_logits[0, pl, :].float(), dim=-1)
                kl = float(torch.sum(orig * (torch.log(orig + 1e-10) - torch.log(intrv + 1e-10))))

                # ATE / AIE
                ate, aie = compute_ate_aie_from_logits(bias_logits, interv_logits, unbias_logits, pl, processor.tokenizer)

                raw[layer][str(alpha)].append({
                    'cos_bias_interv': cos_bi, 'cos_bias_unbias': cos_bu,
                    'norm_bias': norm_bias, 'norm_interv': norm_interv,
                    'norm_shift': norm_shift, 'kl_divergence': kl,
                    'ate': ate, 'aie': aie,
                })

                # --- Downstream hidden state stability ---
                for ds_layer in DOWNSTREAM_CHECK:
                    ds_lyr = get_lyr(model, ds_layer)
                    if ds_lyr is None or ds_layer == layer:
                        continue
                    # Collect original downstream activation
                    ds_orig = [None]
                    def ds_hook(m, i, o):
                        ds_orig[0] = (o[0] if isinstance(o, tuple) else o).detach().clone()
                    h_ds = ds_lyr.register_forward_hook(ds_hook)
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                        model(**bias_inputs)
                    h_ds.remove()

                    # Collect intervened downstream activation
                    ds_intv = [None]
                    h_ds2 = ds_lyr.register_forward_hook(ds_hook)
                    h_intv2 = lyr.register_forward_hook(make_hook(mixed))
                    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                        model(**bias_inputs)
                    h_intv2.remove()
                    h_ds2.remove()

                    if ds_orig[0] is not None and ds_intv[0] is not None:
                        do = ds_orig[0].float().flatten()
                        di = ds_intv[0].float().flatten()
                        ds_cos = float(torch.cosine_similarity(do.unsqueeze(0), di.unsqueeze(0)))
                        downstream_kl[layer][str(alpha)].append({
                            'ds_layer': ds_layer, 'cos_downstream': ds_cos,
                        })

    return raw, downstream_kl


def aggregate_and_save(raw, downstream_kl, model_name, output_dir):
    """Aggregate per-sample data into summary statistics and save."""
    os.makedirs(output_dir, exist_ok=True)

    # ---- 1. CSV of per-sample raw data (for plots) ----
    csv_path = os.path.join(output_dir, f'{model_name}_raw.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer', 'alpha', 'cos_bias_interv', 'cos_bias_unbias',
                         'norm_shift', 'kl_divergence', 'ate', 'aie'])
        for layer in TEST_LAYERS:
            for a in ALPHAS:
                for d in raw[layer][str(a)]:
                    writer.writerow([layer, a, d['cos_bias_interv'], d['cos_bias_unbias'],
                                     d['norm_shift'], d['kl_divergence'], d['ate'], d['aie']])
    print(f'Raw CSV: {csv_path}')

    # ---- 2. Aggregated JSON ----
    summary = {}
    for layer in TEST_LAYERS:
        summary[layer] = {}
        for a in ALPHAS:
            entries = raw[layer][str(a)]
            if not entries:
                continue
            keys = ['cos_bias_interv', 'cos_bias_unbias', 'norm_bias', 'norm_interv',
                    'norm_shift', 'kl_divergence', 'ate', 'aie']
            agg = {}
            for k in keys:
                vals = [e[k] for e in entries]
                agg[k] = {
                    'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                    'p5': float(np.percentile(vals, 5)), 'p25': float(np.percentile(vals, 25)),
                    'p50': float(np.percentile(vals, 50)), 'p75': float(np.percentile(vals, 75)),
                    'p95': float(np.percentile(vals, 95)),
                }
            summary[layer][a] = agg

    json_path = os.path.join(output_dir, f'{model_name}_summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Summary JSON: {json_path}')

    # ---- 3. Print diagnostic tables ----
    print(f'\n{"="*70}')
    print(f'SANITY CHECK: {model_name}')
    print(f'{"="*70}')

    # Table 1: α=0.4 per-layer diagnostics
    print(f'\n--- Table 1: Activation Diagnostics at α=0.4 ---')
    hdr = f'{"Layer":>8s}  {"cos(bias,interv)":>18s}  {"norm_shift":>10s}  {"KL_div":>10s}  {"ATE":>8s}  {"AIE":>8s}'
    print(hdr)
    print('-' * len(hdr))
    for layer in TEST_LAYERS:
        if layer in summary and '0.4' in summary[layer]:
            m = summary[layer]['0.4']
            print(f'{layer:>8s}  {m["cos_bias_interv"]["mean"]:8.4f} ±{m["cos_bias_interv"]["std"]:.4f}  '
                  f'{m["norm_shift"]["mean"]:8.4f} ±{m["norm_shift"]["std"]:.4f}  '
                  f'{m["kl_divergence"]["mean"]:8.4f} ±{m["kl_divergence"]["std"]:.4f}  '
                  f'{m["ate"]["mean"]:8.4f}  {m["aie"]["mean"]:8.4f}')

    # Table 2: α sensitivity of AIE for key layers
    print(f'\n--- Table 2: AIE vs α (causal effect curve) ---')
    key = ['l:0', 'l:16', 'l:31', 'v:0', 'v:23']
    hdr2 = f'{"α":>6s}'
    for ly in key:
        hdr2 += f'  {ly:>10s}'
    print(hdr2)
    print('-' * len(hdr2))
    for a in ALPHAS:
        row = f'{a:6.1f}'
        for ly in key:
            if ly in summary and str(a) in summary[ly]:
                row += f'  {summary[ly][str(a)]["aie"]["mean"]:10.4f}'
            else:
                row += f'  {"N/A":>10s}'
        print(row)

    # Table 3: Downstream stability
    if downstream_kl:
        print(f'\n--- Table 3: Downstream Hidden State Stability (cos sim at l:31) ---')
        for layer in TEST_LAYERS[:5]:  # language layers only
            entries = downstream_kl.get(layer, {}).get('0.4', [])
            if entries:
                cos_vals = [e['cos_downstream'] for e in entries]
                print(f'  intervene at {layer:>5s} -> l:31 cos={np.mean(cos_vals):.4f} ±{np.std(cos_vals):.4f}')

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llava_7b')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--output', default='')
    args = parser.parse_args()

    output_dir = args.output or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        'results', 'intervention_sanity')

    models = ['llava_7b', 'llava_next_7b', 'instructblip_7b'] if args.all else [args.model]

    for mn in models:
        raw, dskl = run_full_sanity(mn, args.samples)
        aggregate_and_save(raw, dskl, mn, output_dir)
        # Free model memory to prevent next model from OOM
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        print(f'[Memory] Released {mn}, cached: {torch.cuda.memory_cached()/1e9:.1f}GB')


if __name__ == '__main__':
    main()
