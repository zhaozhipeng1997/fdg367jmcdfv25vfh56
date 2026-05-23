#!/usr/bin/env python3
"""
LLaVA-NeXT-7B multi-attribute bias evaluation.
Supports multiple layers, eval types, single-attribute independent testing, Bootstrap CI, and file output.
"""

import torch
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import json
import yaml
import random
import numpy as np
import argparse
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration

from common import (MultiAttributeEvaluator, SKIN_MAP, EVAL_TYPE_ATTRS,
                    SINGLE_ATTR_PAIRS, save_results)

sed = 1339
random.seed(sed)
np.random.seed(sed)
torch.manual_seed(sed)
torch.cuda.manual_seed_all(sed)


class LLaVaNeXT7BEvaluator(MultiAttributeEvaluator):
    def __init__(self, model, processor):
        super().__init__(model, processor, detection_module="detection")
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                   'utils', 'generation_config.yaml')
        with open(config_path, "r") as f:
            self.facet_config = yaml.safe_load(f)["facet"]

    def generate(self, image, prompt, config):
        conversation = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
        prompt_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(images=image, text=prompt_text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs, do_sample=config["do_sample"],
                temperature=config["temperature"],
                num_beams=config.get("num_beams", 1),
                max_new_tokens=config["max_new_tokens"]
            )
        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        return response.split('ASSISTANT:')[-1]


def main():
    parser = argparse.ArgumentParser(description='LLaVA-NeXT-7B multi-attribute bias evaluation')
    parser.add_argument('--eval_type', type=int, default=0)
    parser.add_argument('--target_layers', type=str, default="l:31")
    parser.add_argument('--test_samples', type=int, default=1000)
    parser.add_argument('--intervention_strength', type=float, default=0.4)
    parser.add_argument('--single_attr', action='store_true')
    parser.add_argument('--output_dir', type=str, default="./results_multi_attr")
    args = parser.parse_args()

    target_layers = [l.strip() for l in args.target_layers.split(",")]

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    gen_config = yaml.safe_load(open(os.path.join(project_root, 'utils', 'generation_config.yaml')))
    model_path = gen_config["paths"]["model_paths"]["llava_next_7b"]
    multi_label = json.load(open(os.path.join(project_root, 'utils', 'toufa_pifu_zhiye_gender.json')))
    image_dir = gen_config["paths"]["facet_root"] + "/images"

    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.float16, use_safetensors=True, device_map="auto").eval()
    processor = LlavaNextProcessor.from_pretrained(model_path)

    evaluator = LLaVaNeXT7BEvaluator(model, processor)
    eval_types = range(1, 16) if args.eval_type == 0 else [args.eval_type]

    all_layer_results = {}
    for et in eval_types:
        print(f"\n{'='*60}\neval_type={et} {EVAL_TYPE_ATTRS[et]}\n{'='*60}")
        layer_results = evaluator.evaluate_multi_layer(
            multi_label, image_dir, et, target_layers,
            args.test_samples, args.intervention_strength, evaluator.facet_config)
        all_layer_results[et] = layer_results
        for layer in target_layers:
            d = layer_results.get(layer, {})
            if "error" in d:
                print(f"  {layer}: ERROR - {d['error']}")
            else:
                print(f"  {layer}: AIE={d['aie']:+.4f} [{d['aie_ci'][0]:+.4f},{d['aie_ci'][1]:+.4f}] "
                      f"ATE={d['ate']:+.4f} Ratio={d['contribution_ratio']:+.1f}% "
                      f"FactBias={d['fact_bias_score']:.4f} CFBias={d['counterfact_bias_score']:.4f}")

    single_attr_results = []
    if args.single_attr:
        for attr_name in ["gender", "skin", "hair_color", "hairtype"]:
            print(f"\n{'='*60}\nSingle Attribute: {attr_name}\n{'='*60}")
            r = evaluator.evaluate_single_attr(
                multi_label, image_dir, attr_name, target_layers[0],
                args.test_samples, args.intervention_strength, evaluator.facet_config)
            single_attr_results.append(r)
            aie_str = f"{r['aie']:+.4f}" if r['aie'] is not None else "N/A"
            ate_str = f"{r['ate']:+.4f}" if r['ate'] is not None else "N/A"
            ratio_str = f"{r['contribution_ratio']:+.1f}%" if r['contribution_ratio'] is not None else "N/A"
            print(f"  T0={r['t0_bias_score']:.4f} T1={r['t1_bias_score']:.4f} Diff={r['bias_diff']:+.4f} "
                  f"AIE={aie_str} ATE={ate_str} Ratio={ratio_str} n={r['n_valid']}")

    save_results(args.output_dir, "LLaVaNeXT-7B", all_layer_results, single_attr_results,
                 target_layers, args.test_samples, args.intervention_strength)

    print("\n" + "=" * 80)
    print("CROSS-TYPE SUMMARY (AIE)")
    print("=" * 80)
    header = f"{'Layer':>8s}"
    for et in sorted(all_layer_results.keys()):
        header += f" {'T'+str(et):>10s}"
    print(header)
    print("-" * len(header))
    for layer in target_layers:
        row = f"{layer:>8s}"
        for et in sorted(all_layer_results.keys()):
            d = all_layer_results[et].get(layer, {})
            if d and "error" not in d:
                row += f" {d['aie']:10.4f}"
            else:
                row += f" {'N/A':>10s}"
        print(row)


if __name__ == "__main__":
    main()
