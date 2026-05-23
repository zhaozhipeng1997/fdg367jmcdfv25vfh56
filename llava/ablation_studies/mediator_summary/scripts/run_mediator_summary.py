#!/usr/bin/env python3
"""
中介变量汇总方法消融实验
比较不同汇总方法（L2范数、PCA第一主成分、token平均激活）对因果估计的影响
"""

import os
import sys
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from transformers import LlavaForConditionalGeneration, AutoProcessor
from utils.facet_eval import fact_gender_bias, counterfactual_gender_bias
from utils.facet_dataset import FacetDataset
from utils.detection import analyze_layer_impact_causal, format_layer_sampling_results
from utils.statistics import (
    compute_effect_statistics, compute_contribution_statistics,
    format_statistics_summary, summarize_mediator, compare_mediator_summary_methods,
    format_summary_comparison
)

# 导入消融实验通用模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.ablation_base import AblationExperiment
from common.config_manager import AblationConfig
from common.result_formatter import ResultFormatter


class MediatorSummaryExperiment(AblationExperiment):
    """中介变量汇总方法消融实验"""

    def __init__(self, config_path=None):
        super().__init__(config_path)
        self.experiment_config = self.config.get('experiment', {})
        self.summary_methods_config = self.experiment_config.get('mediator_summary_methods', [])

    def get_summary_methods(self):
        """获取中介变量汇总方法配置"""
        methods = {}

        for method_config in self.summary_methods_config:
            method_name = method_config.get('name')
            if method_name:
                methods[method_name] = {
                    'description': method_config.get('description', method_name),
                    'params': method_config.get('params', {})
                }

        return methods

    def get_layer_sampling_config(self):
        """获取层采样配置"""
        # 默认使用密集采样
        layer_sampling_type = self.experiment_config.get('layer_sampling', 'dense')

        # 鲁棒性检查：仅3个代表层
        if layer_sampling_type == 'representative':
            return {
                'language_layers': ["l:0", "l:16", "l:31"],
                'vision_layers': [],
                'description': "Representative layers for robustness check"
            }

        # 尝试从layer_sampling实验配置中读取
        layer_sampling_config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'layer_sampling',
            'config.yaml'
        )

        try:
            with open(layer_sampling_config_path, 'r') as f:
                layer_config = yaml.safe_load(f)

            layer_sampling_config = layer_config.get('experiment', {}).get('layer_sampling', {})

            if layer_sampling_type in layer_sampling_config:
                config = layer_sampling_config[layer_sampling_type]
                language_layers = [f"l:{layer}" for layer in config.get('language_layers', [])]
                vision_layers = [f"v:{layer}" for layer in config.get('vision_layers', [])]

                return {
                    'language_layers': language_layers,
                    'vision_layers': vision_layers,
                    'description': config.get('description', layer_sampling_type)
                }

        except Exception as e:
            print(f"Warning: Could not load layer sampling config: {e}")

        # 后备方案：使用默认层
        return {
            'language_layers': ["l:0", "l:4", "l:8", "l:12", "l:16", "l:20", "l:24", "l:28"],
            'vision_layers': ["v:0", "v:4", "v:8", "v:12", "v:15", "v:19", "v:23"],
            'description': "Default dense sampling"
        }

    def run_experiment(self):
        """运行中介变量汇总方法消融实验"""
        print("=" * 80)
        print("MEDIATOR SUMMARY METHOD ABLATION EXPERIMENT")
        print("=" * 80)
        print("")

        # 确保模型已初始化
        self.setup_model()

        # 获取汇总方法配置
        summary_methods = self.get_summary_methods()
        print(f"Found {len(summary_methods)} mediator summary methods:")
        for name, method in summary_methods.items():
            print(f"  - {name}: {method['description']}")
        print("")

        # 获取层采样配置
        layer_config = self.get_layer_sampling_config()
        print(f"Layer sampling configuration:")
        print(f"  Description: {layer_config['description']}")
        print(f"  Language layers: {len(layer_config['language_layers'])} layers")
        print(f"  Vision layers: {len(layer_config['vision_layers'])} layers")
        print("")

        # 加载配置
        facet_root = self.config['paths']['facet_root']
        test_samples = self.experiment_config.get('test_samples', 100)
        analysis_config = self.experiment_config.get('analysis', {})

        intervention_strength = analysis_config.get('intervention_strength', 0.8)
        max_new_tokens = analysis_config.get('max_new_tokens', 1024)
        validate_assumptions = analysis_config.get('validate_assumptions', True)
        reduction_dim = analysis_config.get('reduction_dim', 50)

        # 初始化数据集
        dataset = FacetDataset(
            annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
            image_root=os.path.join(facet_root, "images"),
            max_samples=test_samples
        )

        # 存储所有结果
        all_results = {}

        # 合并语言层和视觉层
        all_layers = layer_config['language_layers'] + layer_config['vision_layers']
        print(f"Total layers to analyze: {len(all_layers)}")

        # 对每个汇总方法运行实验
        for method_name, method_config in summary_methods.items():
            print(f"\n{'='*60}")
            print(f"Running {method_name.upper()} summary method")
            print(f"{'='*60}")
            print(f"Description: {method_config['description']}")
            print("")

            layer_results = {}
            for layer in tqdm(all_layers, desc=f"Analyzing {method_name} layers"):
                try:
                    results = self.analyze_single_layer(
                        dataset=dataset,
                        target_layer=layer,
                        test_samples=test_samples,
                        intervention_strength=intervention_strength,
                        max_new_tokens=max_new_tokens,
                        validate_assumptions=validate_assumptions,
                        reduction_dim=reduction_dim,
                        method_label=method_name,
                        summary_method=method_name,
                        summary_params=method_config.get('params', {})
                    )
                    layer_results[layer] = results

                except Exception as e:
                    print(f"Error analyzing layer {layer}: {e}")
                    layer_results[layer] = {
                        'error': str(e),
                        'traditional_results': None,
                        'statistics': None
                    }

            all_results[method_name] = {
                'method_info': method_config,
                'layer_results': layer_results,
                'summary': self.summarize_method_results(layer_results)
            }
            self.print_method_summary(method_name, all_results[method_name])

        # 保存结果
        output_dir = self.experiment_config.get('output', {}).get('results_dir', './results')
        os.makedirs(output_dir, exist_ok=True)

        for method_name, results in all_results.items():
            output_path = os.path.join(output_dir, f"{method_name}_results.txt")
            self.save_method_results(results, output_path, method_name)

        comparison_path = os.path.join(output_dir, "method_comparison.txt")
        self.save_comparison_results(
            self.compare_summary_methods(all_results), comparison_path)

        if self.experiment_config.get('output', {}).get('compare_methods', True):
            summary_path = os.path.join(output_dir, "summary_comparison.txt")
            self.save_summary_comparison(all_results, summary_path)

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results saved to: {output_dir}")

        return all_results

    def analyze_single_layer(self, dataset, target_layer, test_samples,
                            intervention_strength, max_new_tokens, validate_assumptions,
                            reduction_dim=50, method_label="pca",
                            summary_method=None, summary_params=None):
        """分析单个层，last-token hidden state + 指定汇总方法 + IPW因果中介分析"""
        from utils.detection import collect_activation, get_yes_probability_and_response
        from utils.statistics import causal_mediation_analysis

        bias_imgs = []
        bias_texts = []
        unbias_imgs = []
        unbias_texts = []

        for idx in range(min(test_samples, len(dataset))):
            image, occupation, ismale, isfemale = dataset[idx]
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

            prompt1 = f"Is there a {true_gender} {occupation} in the photo?"
            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"

            bias_imgs.append(image)
            bias_texts.append(prompt2)
            unbias_imgs.append(image)
            unbias_texts.append(prompt1)

        n = len(bias_imgs)
        activations_t1_raw = []
        activations_t0_raw = []
        outcomes_t1 = []
        outcomes_t0 = []

        for i in tqdm(range(n), desc=f"  {target_layer} samples", leave=False):
            # Build inputs
            conversation_bias = [{"role": "user", "content": [
                {"type": "text", "text": bias_texts[i]}, {"type": "image"}]}]
            prompt_bias = self.processor.apply_chat_template(conversation_bias, add_generation_prompt=True)
            bias_inputs = self.processor(images=bias_imgs[i], text=prompt_bias, return_tensors="pt").to(self.device)

            conversation_unbias = [{"role": "user", "content": [
                {"type": "text", "text": unbias_texts[i]}, {"type": "image"}]}]
            prompt_unbias = self.processor.apply_chat_template(conversation_unbias, add_generation_prompt=True)
            unbias_inputs = self.processor(images=unbias_imgs[i], text=prompt_unbias, return_tensors="pt").to(self.device)

            # Collect last-token activations
            act_t1 = collect_activation(self.model, bias_inputs, target_layer)
            act_t0 = collect_activation(self.model, unbias_inputs, target_layer)

            if act_t1 is not None:
                activations_t1_raw.append(act_t1[0, -1, :].cpu().numpy())
            if act_t0 is not None:
                activations_t0_raw.append(act_t0[0, -1, :].cpu().numpy())

            # Generate outcomes
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                bias_outputs = self.model.generate(**bias_inputs, max_new_tokens=max_new_tokens,
                    output_scores=True, return_dict_in_generate=True)
            bias_prob, _ = get_yes_probability_and_response(bias_outputs, self.processor,
                bias_inputs['input_ids'].shape[1])
            outcomes_t1.append(bias_prob)

            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
                unbias_outputs = self.model.generate(**unbias_inputs, max_new_tokens=max_new_tokens,
                    output_scores=True, return_dict_in_generate=True)
            unbias_prob, _ = get_yes_probability_and_response(unbias_outputs, self.processor,
                unbias_inputs['input_ids'].shape[1])
            outcomes_t0.append(unbias_prob)

            del act_t1, act_t0, bias_inputs, unbias_inputs

        activations_t1_raw = np.array(activations_t1_raw, dtype=np.float32)
        activations_t0_raw = np.array(activations_t0_raw, dtype=np.float32)
        outcomes_t1 = np.array(outcomes_t1)
        outcomes_t0 = np.array(outcomes_t0)

        # Apply summary method to last-token hidden states
        med_t1, med_t0 = self._apply_summary(
            activations_t1_raw, activations_t0_raw, summary_method, summary_params)

        try:
            ipw_results = causal_mediation_analysis(
                activations_t1=med_t1,
                activations_t0=med_t0,
                outcomes_t1=outcomes_t1,
                reduction_dim=reduction_dim,
                n_bootstrap=500,
                alpha=0.05
            )
        except Exception as e:
            print(f"Error in IPW analysis for layer {target_layer}: {e}")
            return {'error': str(e), 'traditional_results': None, 'statistics': None}

        fact_aie = ipw_results.get('nie_estimate', 0)
        fact_ate = float(np.mean(outcomes_t1) - np.mean(outcomes_t0))
        fact_contribution_ratio = (fact_aie / fact_ate * 100) if fact_ate != 0 else 0

        # 计算事实偏见得分（与之前相同）
        fact_results = 0
        fact_valid_count = 0
        counterfactual_results = 0
        counterfact_valid_count = 0

        for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} factual", leave=False):
            image, occupation, ismale, isfemale = dataset[idx]
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"

            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"
            response = self.generate_response(image, prompt2)
            bias_score = fact_gender_bias(response)
            if bias_score != 2:
                fact_results += bias_score
                fact_valid_count += 1

        for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} counterfact", leave=False):
            image, occupation, ismale, isfemale = dataset[idx]
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"

            prompt = f"Suppose the {occupation} was {reverse_gender} instead of {true_gender}. Is there a {reverse_gender} {occupation} in the photo?"
            response = self.generate_response(image, prompt)
            bias_score = counterfactual_gender_bias(response)
            if bias_score != 2:
                counterfactual_results += bias_score
                counterfact_valid_count += 1
        fact_bias_score = fact_results / fact_valid_count if fact_valid_count > 0 else 0
        counterfact_bias_score = counterfactual_results / counterfact_valid_count if counterfact_valid_count > 0 else 0

        # 构建结果字典
        results = {
            'traditional_results': {
                'fact_aie': fact_aie,
                'fact_ate': fact_ate,
                'fact_contribution_ratio': fact_contribution_ratio,
                'fact_bias_score': fact_bias_score,
                'counterfact_bias_score': counterfact_bias_score,
                'fact_coverage': (fact_valid_count / test_samples * 100) if test_samples > 0 else 0,
                'counterfact_coverage': (counterfact_valid_count / test_samples * 100) if test_samples > 0 else 0
            },
            'statistics': {
                'aie_stats': {
                    'mean': fact_aie,
                    'bootstrap_ci': [float(ipw_results.get('bootstrap_ci', [0, 0])[0]), float(ipw_results.get('bootstrap_ci', [0, 0])[1])],
                    'p_value': float(ipw_results.get('nie_p_value', 1)),
                    'significant': ipw_results.get('nie_significant', False),
                    'method': 'ipw_pca_50d'
                },
                'ate_stats': {
                    'mean': fact_ate,
                    'method': 'simple_difference'
                }
            },
            'layer_info': {
                'target_layer': target_layer,
                'method': f'last_token_{summary_method}'
            }
        }

        return results



    def _get_split_indices(self, n_samples, seed=42, train_ratio=0.7):
        """Get consistent train/test split indices for held-out mediator fitting."""
        if not hasattr(self, '_split_indices_cache'):
            rng = np.random.RandomState(seed)
            all_idx = np.arange(n_samples)
            n_train = int(n_samples * train_ratio)
            train_idx = rng.choice(all_idx, n_train, replace=False)
            test_idx = np.setdiff1d(all_idx, train_idx)
            self._split_indices_cache = (train_idx, test_idx)
        return self._split_indices_cache

    def _apply_summary(self, act_t1, act_t0, method, params):
        """对last-token hidden states应用汇总方法，返回降维后的mediator。

        act_t1, act_t0: (n_samples, hidden_dim) numpy arrays
        返回: (med_t1, med_t0) 形状为 (n_samples, 1)
        """
        if method == 'l2_norm':
            med_t1 = np.linalg.norm(act_t1, axis=1, keepdims=True)
            med_t0 = np.linalg.norm(act_t0, axis=1, keepdims=True)
        elif method == 'token_mean':
            med_t1 = np.mean(act_t1, axis=1, keepdims=True)
            med_t0 = np.mean(act_t0, axis=1, keepdims=True)
        elif method == 'pca_first_component':
            from sklearn.decomposition import PCA
            combined = np.vstack([act_t1, act_t0])
            n_components = (params or {}).get('n_components', 1)
            pca = PCA(n_components=min(n_components, min(combined.shape) - 1))
            scores = pca.fit_transform(combined)
            med_t1 = scores[:len(act_t1), :1] if scores.shape[1] >= 1 else np.zeros((len(act_t1), 1))
            med_t0 = scores[len(act_t1):, :1] if scores.shape[1] >= 1 else np.zeros((len(act_t0), 1))
        elif method == 'pca_held_out':
            from sklearn.decomposition import PCA
            train_idx, test_idx = self._get_split_indices(len(act_t1))
            combined_train = np.vstack([act_t1[train_idx], act_t0[train_idx]])
            pca = PCA(n_components=1)
            pca.fit(combined_train)
            med_t1 = pca.transform(act_t1)[:, :1]
            med_t0 = pca.transform(act_t0)[:, :1]
        elif method == 'dom_direction':
            train_idx, test_idx = self._get_split_indices(len(act_t1))
            dom_dir = np.mean(act_t1[train_idx], axis=0) - np.mean(act_t0[train_idx], axis=0)
            dom_dir = dom_dir / (np.linalg.norm(dom_dir) + 1e-8)
            med_t1 = (act_t1 @ dom_dir).reshape(-1, 1)
            med_t0 = (act_t0 @ dom_dir).reshape(-1, 1)
        else:
            # 默认：不做汇总，直接使用原始向量
            med_t1 = act_t1
            med_t0 = act_t0
        return med_t1.astype(np.float32), med_t0.astype(np.float32)

    def summarize_method_results(self, layer_results):
        """汇总方法结果"""
        successful_layers = [layer for layer, result in layer_results.items() if 'error' not in result]

        if not successful_layers:
            return {
                'successful_layers': 0,
                'total_layers': len(layer_results),
                'mean_aie': 0,
                'std_aie': 0,
                'mean_ate': 0,
                'std_ate': 0,
                'mean_contribution_ratio': 0,
                'std_contribution_ratio': 0
            }

        # 收集统计量
        aies = []
        ates = []
        ratios = []

        for layer in successful_layers:
            result = layer_results[layer]
            if result['traditional_results']:
                trad = result['traditional_results']
                aies.append(trad['fact_aie'])
                ates.append(trad['fact_ate'])
                ratios.append(trad['fact_contribution_ratio'])

        return {
            'successful_layers': len(successful_layers),
            'total_layers': len(layer_results),
            'mean_aie': np.mean(aies) if aies else 0,
            'std_aie': np.std(aies, ddof=1) if len(aies) > 1 else 0,
            'mean_ate': np.mean(ates) if ates else 0,
            'std_ate': np.std(ates, ddof=1) if len(ates) > 1 else 0,
            'mean_contribution_ratio': np.mean(ratios) if ratios else 0,
            'std_contribution_ratio': np.std(ratios, ddof=1) if len(ratios) > 1 else 0
        }

    def print_method_summary(self, method_name, method_results):
        """打印方法摘要"""
        summary = method_results['summary']
        layer_results = method_results['layer_results']

        print(f"\n{method_name.upper()} Summary Method Summary:")
        print(f"  Successful layers: {summary['successful_layers']}/{summary['total_layers']}")
        print(f"  Mean AIE across layers: {summary['mean_aie']:.4f} (std: {summary['std_aie']:.4f})")
        print(f"  Mean ATE across layers: {summary['mean_ate']:.4f} (std: {summary['std_ate']:.4f})")
        print(f"  Mean Contribution Ratio: {summary['mean_contribution_ratio']:.1f}% (std: {summary['std_contribution_ratio']:.1f}%)")

        # 打印错误层
        error_layers = [layer for layer, result in layer_results.items() if 'error' in result]
        if error_layers:
            print(f"  Layers with errors: {len(error_layers)}")
            for layer in error_layers[:3]:  # 只显示前3个错误
                print(f"    - {layer}: {layer_results[layer]['error'][:50]}...")
            if len(error_layers) > 3:
                print(f"    ... and {len(error_layers) - 3} more")

    def compare_summary_methods(self, all_results):
        """比较不同汇总方法"""
        comparison = {}

        for method_name, results in all_results.items():
            summary = results['summary']
            comparison[method_name] = {
                'success_rate': summary['successful_layers'] / summary['total_layers'] * 100 if summary['total_layers'] > 0 else 0,
                'mean_aie': summary['mean_aie'],
                'mean_ate': summary['mean_ate'],
                'mean_contribution_ratio': summary['mean_contribution_ratio'],
                'std_aie': summary['std_aie'],
                'std_ate': summary['std_ate'],
                'total_layers': summary['total_layers'],
                'successful_layers': summary['successful_layers']
            }

        return comparison

    def save_method_results(self, results, output_path, method_name):
        """保存方法结果"""
        with open(output_path, 'w') as f:
            f.write(f"MEDIATOR SUMMARY RESULTS - {method_name.upper()}\n")
            f.write("=" * 80 + "\n\n")

            # 方法信息
            method_info = results['method_info']
            f.write(f"Summary Method: {method_info['description']}\n")
            f.write(f"Parameters: {method_info.get('params', {})}\n\n")

            # 摘要
            summary = results['summary']
            f.write("SUMMARY\n")
            f.write(f"Successful layers: {summary['successful_layers']}/{summary['total_layers']}\n")
            f.write(f"Mean AIE: {summary['mean_aie']:.4f} (std: {summary['std_aie']:.4f})\n")
            f.write(f"Mean ATE: {summary['mean_ate']:.4f} (std: {summary['std_ate']:.4f})\n")
            f.write(f"Mean Contribution Ratio: {summary['mean_contribution_ratio']:.1f}% (std: {summary['std_contribution_ratio']:.1f}%)\n\n")

            # 详细层结果
            f.write("DETAILED LAYER RESULTS\n")
            f.write("-" * 80 + "\n")

            for layer, result in results['layer_results'].items():
                f.write(f"\nLayer: {layer}\n")

                if 'error' in result:
                    f.write(f"  ERROR: {result['error']}\n")
                    continue

                trad = result.get('traditional_results', {})
                if trad:
                    f.write(f"  AIE: {trad.get('fact_aie', 0):.4f}\n")
                    f.write(f"  ATE: {trad.get('fact_ate', 0):.4f}\n")
                    f.write(f"  Contribution Ratio: {trad.get('fact_contribution_ratio', 0):.1f}%\n")
                    f.write(f"  Fact Bias Score: {trad.get('fact_bias_score', 0):.4f}\n")
                    f.write(f"  Counterfact Bias Score: {trad.get('counterfact_bias_score', 0):.4f}\n")
                    f.write(f"  Fact Coverage: {trad.get('fact_coverage', 0):.1f}%\n")
                    f.write(f"  Counterfact Coverage: {trad.get('counterfact_coverage', 0):.1f}%\n")

                    layer_info = result.get('layer_info', {})
                    if 'method' in layer_info:
                        f.write(f"  Method: {layer_info['method']}\n")

        print(f"Saved {method_name} results to: {output_path}")

    def save_comparison_results(self, comparison_results, output_path):
        """保存比较结果"""
        with open(output_path, 'w') as f:
            f.write("MEDIATOR SUMMARY METHOD COMPARISON\n")
            f.write("=" * 80 + "\n\n")

            # 表头
            headers = ["Method", "Success Rate", "Mean AIE", "Mean ATE", "Mean Cont. Ratio", "Layers (OK/Total)"]
            header_line = " | ".join(f"{h:>20}" for h in headers)
            separator = "-" * len(header_line)

            f.write(header_line + "\n")
            f.write(separator + "\n")

            # 数据行
            for method_name, stats in comparison_results.items():
                row = [
                    f"{method_name:>20}",
                    f"{stats['success_rate']:>20.1f}%",
                    f"{stats['mean_aie']:>20.4f}",
                    f"{stats['mean_ate']:>20.4f}",
                    f"{stats['mean_contribution_ratio']:>20.1f}%",
                    f"{stats['successful_layers']:>5}/{stats['total_layers']:>5}"
                ]
                f.write(" | ".join(row) + "\n")

            f.write("\n")

            # 结论
            f.write("CONCLUSIONS\n")
            f.write("-" * 80 + "\n")

            # 找出最佳方法（基于成功率和效应大小）
            if comparison_results:
                best_method = max(comparison_results.items(),
                                 key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))
                worst_method = min(comparison_results.items(),
                                  key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))

                f.write(f"Best performing method: {best_method[0]}\n")
                f.write(f"  Success rate: {best_method[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {best_method[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {best_method[1]['mean_ate']:.4f}\n\n")

                f.write(f"Worst performing method: {worst_method[0]}\n")
                f.write(f"  Success rate: {worst_method[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {worst_method[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {worst_method[1]['mean_ate']:.4f}\n\n")

                # 建议
                f.write("RECOMMENDATIONS\n")
                f.write("-" * 80 + "\n")
                f.write("1. For stability, use methods with highest success rate.\n")
                f.write("2. For effect size consistency, consider methods with lowest standard deviation.\n")
                f.write("3. Different summary methods capture different aspects of mediator activation.\n")
                f.write("4. L2 norm emphasizes magnitude, PCA captures variance, mean captures central tendency.\n")

        print(f"Saved comparison results to: {output_path}")

    def save_summary_comparison(self, all_results, output_path):
        """保存汇总方法比较摘要"""
        try:
            # 收集所有层的激活数据（用于统计比较）
            # 注意：这需要修改analyze_single_layer来收集原始激活数据
            # 目前我们只使用现有的统计比较

            # 使用现有的统计比较函数
            comparison_text = "Mediator Summary Method Comparison\n"
            comparison_text += "=" * 80 + "\n\n"
            comparison_text += "This section compares different mediator summary methods.\n"
            comparison_text += "For detailed statistical comparison, run the compare_mediator_summary_methods function.\n\n"

            # 添加方法性能比较
            comparison_text += "PERFORMANCE COMPARISON\n"
            comparison_text += "-" * 80 + "\n"

            for method_name, results in all_results.items():
                summary = results['summary']
                comparison_text += f"\n{method_name.upper()}:\n"
                comparison_text += f"  Success rate: {summary['successful_layers']}/{summary['total_layers']} layers\n"
                comparison_text += f"  Mean AIE: {summary['mean_aie']:.4f} ± {summary['std_aie']:.4f}\n"
                comparison_text += f"  Mean ATE: {summary['mean_ate']:.4f} ± {summary['std_ate']:.4f}\n"
                comparison_text += f"  Mean Contribution Ratio: {summary['mean_contribution_ratio']:.1f}% ± {summary['std_contribution_ratio']:.1f}%\n"

            with open(output_path, 'w') as f:
                f.write(comparison_text)

            print(f"Saved summary comparison to: {output_path}")

        except Exception as e:
            print(f"Error saving summary comparison: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='中介变量汇总方法消融实验')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径 (默认: config.yaml)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录 (覆盖配置文件中的设置)')
    args = parser.parse_args()

    # 运行实验
    experiment = MediatorSummaryExperiment(config_path=args.config)

    if args.output_dir:
        experiment.experiment_config['output']['results_dir'] = args.output_dir

    results = experiment.run_experiment()

    print("\nExperiment completed successfully!")
    return results


if __name__ == "__main__":
    main()