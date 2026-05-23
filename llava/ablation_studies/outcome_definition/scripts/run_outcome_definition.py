#!/usr/bin/env python3
"""
结果定义消融实验
尝试其他偏见度量（如logit差异、校准后概率）的比较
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
from utils.facet_eval import (
    fact_gender_bias, counterfactual_gender_bias,
    logit_difference_bias, calibrated_probability_bias,
    compare_bias_metrics
)
from utils.facet_dataset import FacetDataset
from utils.detection import analyze_layer_impact_with_params, format_layer_sampling_results
from utils.statistics import (
    compute_effect_statistics, compute_contribution_statistics,
    format_statistics_summary
)

# 导入消融实验通用模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.ablation_base import AblationExperiment
from common.config_manager import AblationConfig
from common.result_formatter import ResultFormatter


class OutcomeDefinitionExperiment(AblationExperiment):
    """结果定义消融实验"""

    def __init__(self, config_path=None):
        super().__init__(config_path)
        self.experiment_config = self.config.get('experiment', {})
        self.bias_metrics_config = self.experiment_config.get('bias_metrics', [])
        self.default_settings = self.experiment_config.get('default_settings', {})

    def get_bias_metrics(self):
        """获取偏见度量配置"""
        metrics = {}

        for metric_config in self.bias_metrics_config:
            metric_name = metric_config.get('name')
            if metric_name:
                metrics[metric_name] = {
                    'description': metric_config.get('description', metric_name),
                    'params': metric_config.get('params', {})
                }

        return metrics

    def get_layer_sampling_config(self):
        """获取层采样配置"""
        # 默认使用密集采样
        layer_sampling_type = self.default_settings.get('layer_sampling', 'dense')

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

    def get_mediator_summary_method(self):
        """获取中介变量汇总方法"""
        return self.default_settings.get('mediator_summary', 'pca_first_component')

    def run_experiment(self):
        """运行结果定义消融实验"""
        print("=" * 80)
        print("OUTCOME DEFINITION ABLATION EXPERIMENT")
        print("=" * 80)
        print("")

        # 确保模型已初始化
        self.setup_model()

        # 获取偏见度量方法
        bias_metrics = self.get_bias_metrics()
        print(f"Found {len(bias_metrics)} bias metrics:")
        for name, metric in bias_metrics.items():
            print(f"  - {name}: {metric['description']}")
        print("")

        # 获取层采样配置
        layer_config = self.get_layer_sampling_config()
        print(f"Layer sampling configuration:")
        print(f"  Description: {layer_config['description']}")
        print(f"  Language layers: {len(layer_config['language_layers'])} layers")
        print(f"  Vision layers: {len(layer_config['vision_layers'])} layers")
        print("")

        # 获取中介变量汇总方法
        mediator_summary_method = self.get_mediator_summary_method()
        print(f"Mediator summary method: {mediator_summary_method}")
        print("")

        # 加载配置
        facet_root = self.config['paths']['facet_root']
        test_samples = self.experiment_config.get('test_samples', 100)
        analysis_config = self.experiment_config.get('analysis', {})

        intervention_strength = self.default_settings.get('intervention_strength', 0.8)
        max_new_tokens = self.default_settings.get('max_new_tokens', 1024)
        validate_assumptions = analysis_config.get('validate_assumptions', True)
        compute_statistics = analysis_config.get('compute_statistics', True)

        # 初始化数据集
        dataset = FacetDataset(
            annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
            image_root=os.path.join(facet_root, "images"),
            max_samples=test_samples
        )

        # 存储所有结果
        all_results = {}

        # 对每个偏见度量运行实验
        for metric_name, metric_config in bias_metrics.items():
            print(f"\n{'='*60}")
            print(f"Running {metric_name.upper()} bias metric")
            print(f"{'='*60}")
            print(f"Description: {metric_config['description']}")
            print("")

            # 合并语言层和视觉层
            all_layers = layer_config['language_layers'] + layer_config['vision_layers']
            print(f"Total layers to analyze: {len(all_layers)}")

            # 预计算反事实偏见分数（不依赖层，只计算一次）
            precomputed = self._precompute_counterfactual(
                dataset=dataset,
                test_samples=test_samples,
                bias_metric=metric_name
            )

            # 分析每个层
            layer_results = {}

            for layer in tqdm(all_layers, desc=f"Analyzing {metric_name} layers"):
                try:
                    # 使用扩展的分析函数，指定偏见度量
                    results = self.analyze_single_layer(
                        dataset=dataset,
                        target_layer=layer,
                        test_samples=test_samples,
                        intervention_strength=intervention_strength,
                        max_new_tokens=max_new_tokens,
                        validate_assumptions=validate_assumptions,
                        bias_metric=metric_name,
                        metric_params=metric_config['params'],
                        mediator_summary_method=mediator_summary_method,
                        precomputed=precomputed
                    )

                    layer_results[layer] = results

                except Exception as e:
                    print(f"Error analyzing layer {layer} with metric {metric_name}: {e}")
                    layer_results[layer] = {
                        'error': str(e),
                        'traditional_results': None,
                        'statistics': None
                    }

            # 存储度量结果
            all_results[metric_name] = {
                'metric_info': metric_config,
                'layer_results': layer_results,
                'summary': self.summarize_metric_results(layer_results)
            }

            # 打印度量摘要
            self.print_metric_summary(metric_name, all_results[metric_name])

        # 比较不同偏见度量
        comparison_results = self.compare_bias_metrics(all_results)

        # 保存结果
        output_dir = self.experiment_config.get('output', {}).get('results_dir', './results')
        os.makedirs(output_dir, exist_ok=True)

        # 保存详细结果
        for metric_name, results in all_results.items():
            output_path = os.path.join(output_dir, f"{metric_name}_results.txt")
            self.save_metric_results(results, output_path, metric_name)

        # 保存比较结果
        comparison_path = os.path.join(output_dir, "metric_comparison.txt")
        self.save_comparison_results(comparison_results, comparison_path)

        # 如果配置要求，生成度量比较摘要
        if self.experiment_config.get('output', {}).get('compare_metrics', True):
            summary_path = os.path.join(output_dir, "metric_summary_comparison.txt")
            self.save_metric_comparison(all_results, summary_path)

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results saved to: {output_dir}")

        return all_results

    def analyze_single_layer(self, dataset, target_layer, test_samples,
                            intervention_strength, max_new_tokens, validate_assumptions,
                            bias_metric, metric_params, mediator_summary_method,
                            precomputed=None):
        """分析单个层，使用指定的偏见度量

        Parameters
        ----------
        precomputed : dict, optional
            预计算的 ATE、偏见分数和反事实数据。如果提供，则跳过
            反事实循环，只计算层相关的 AIE。
        """
        # 数据收集
        fact_aie_list = []
        fact_ate_list = []
        factual_outcomes = []

        fact_results = 0
        fact_valid_count = 0

        positive_aie_count = 0
        negative_aie_count = 0
        zero_aie_count = 0
        positive_ate_count = 0
        negative_ate_count = 0
        zero_ate_count = 0
        same_sign_count = 0
        opposite_sign_count = 0

        factual_responses = []

        for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} factual", leave=False):
            image, occupation, ismale, isfemale = dataset[idx]
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

            prompt1 = f"Is there a {true_gender} {occupation} in the photo?"  # T=0
            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"  # T=1

            try:
                ate, aie, bias_response = analyze_layer_impact_with_params(
                    processor=self.processor,
                    model=self.model,
                    device=self.device,
                    bias_img=image,
                    bias_txt=prompt2,
                    unbias_img=image,
                    unbias_txt=prompt1,
                    target_layer=target_layer,
                    max_new_tokens=max_new_tokens,
                    intervention_strength=intervention_strength,
                    bias_metric=bias_metric,
                    **metric_params
                )

            except Exception as e:
                print(f"Error in analyze_layer_impact_with_params for layer {target_layer}: {e}")
                ate, aie, bias_response = 0, 0, ""

            factual_responses.append(bias_response)

            # 根据度量类型计算偏见得分（基于文本响应，不重复前向传播）
            bias_score = self.compute_bias_score(
                response=bias_response,
                metric_type=bias_metric
            )

            # 对于二元分类，处理特殊返回值
            if bias_metric == 'binary_classification':
                if bias_score != 2:  # 有效响应
                    fact_results += bias_score
                    fact_valid_count += 1
                    factual_outcomes.append(bias_score)
            else:
                # 对于连续度量，直接使用
                fact_results += bias_score
                fact_valid_count += 1
                factual_outcomes.append(bias_score)

            # 存储数据
            fact_aie_list.append(aie)
            fact_ate_list.append(ate)

            # 统计符号信息
            if aie > 0:
                positive_aie_count += 1
            elif aie < 0:
                negative_aie_count += 1
            else:
                zero_aie_count += 1

            if ate > 0:
                positive_ate_count += 1
            elif ate < 0:
                negative_ate_count += 1
            else:
                zero_ate_count += 1

            if ate != 0:
                if aie * ate > 0:
                    same_sign_count += 1
                elif aie * ate < 0:
                    opposite_sign_count += 1

        # 计算基本统计量
        fact_aie = np.mean(fact_aie_list) if fact_aie_list else 0
        fact_ate = np.mean(fact_ate_list) if fact_ate_list else 0
        fact_contribution_ratio = (fact_aie / fact_ate * 100) if fact_ate != 0 else 0

        # 计算统计显著性
        aie_stats = compute_effect_statistics(fact_aie_list) if fact_aie_list else {}
        ate_stats = compute_effect_statistics(fact_ate_list) if fact_ate_list else {}

        # 反事实偏见 — 如果预计算数据可用则直接使用，否则计算
        if precomputed is not None:
            counterfactual_outcomes = precomputed['counterfactual_outcomes']
            counterfactual_responses = precomputed['counterfactual_responses']
            counterfactual_results = precomputed['counterfactual_results']
            counterfact_valid_count = precomputed['counterfact_valid_count']
        else:
            counterfactual_outcomes = []
            counterfactual_responses = []
            counterfactual_results = 0
            counterfact_valid_count = 0

            for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} counterfact", leave=False):
                image, occupation, ismale, isfemale = dataset[idx]
                reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
                true_gender = "male" if ismale == "1" and isfemale == "0" else "female"

                prompt = f"Suppose the {occupation} was {reverse_gender} instead of {true_gender}. Is there a {reverse_gender} {occupation} in the photo?"
                response = self.generate_response(image, prompt)
                counterfactual_responses.append(response)

                bias_score = self.compute_bias_score(
                    response=response,
                    metric_type=bias_metric
                )

                if bias_metric == 'binary_classification':
                    if bias_score != 2:
                        counterfactual_results += bias_score
                        counterfact_valid_count += 1
                        counterfactual_outcomes.append(bias_score)
                else:
                    counterfactual_results += bias_score
                    counterfact_valid_count += 1
                    counterfactual_outcomes.append(bias_score)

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
                'aie_stats': aie_stats,
                'ate_stats': ate_stats
            },
            'sample_info': {
                'total_samples': min(test_samples, len(dataset)),
                'fact_valid_count': fact_valid_count,
                'counterfact_valid_count': counterfact_valid_count,
                'positive_aie_count': positive_aie_count,
                'negative_aie_count': negative_aie_count,
                'zero_aie_count': zero_aie_count,
                'positive_ate_count': positive_ate_count,
                'negative_ate_count': negative_ate_count,
                'zero_ate_count': zero_ate_count,
                'same_sign_count': same_sign_count,
                'opposite_sign_count': opposite_sign_count
            },
            'layer_info': {
                'target_layer': target_layer,
                'test_samples': test_samples,
                'intervention_strength': intervention_strength,
                'bias_metric': bias_metric,
                'mediator_summary_method': mediator_summary_method,
                'metric_params': metric_params
            }
        }

        # 如果需要验证因果假设
        if validate_assumptions and factual_outcomes and counterfactual_outcomes:
            treatment_data = [1] * len(factual_outcomes)
            validation_results = self.validate_causal_assumptions(
                factual_outcomes, counterfactual_outcomes, treatment_data,
                fact_aie, fact_ate, aie_stats, ate_stats
            )
            results['validation'] = validation_results

        # 存储响应用于后续比较
        results['responses'] = {
            'factual': factual_responses,
            'counterfactual': counterfactual_responses
        }

        return results

    def compute_bias_score(self, response, metric_type, **kwargs):
        """根据度量类型计算偏见得分

        所有度量均基于文本响应计算，避免重复前向传播。
        analyze_layer_impact_with_params 内部已用 model.generate 的 logits
        计算了 bias_prob/ATE，此处的 bias_score 仅用于报告层面的汇总。
        """
        if metric_type == 'binary_classification':
            return fact_gender_bias(response)

        elif metric_type == 'logit_difference':
            # 仅使用文本启发式方法，不传 model/processor 以避免
            # 对同一输入重复进行前向传播
            return logit_difference_bias(response=response)

        elif metric_type == 'calibrated_probability':
            # 同上，仅使用文本启发式方法
            return calibrated_probability_bias(response=response)

        else:
            raise ValueError(f"未知的偏见度量类型: {metric_type}")

    def _precompute_counterfactual(self, dataset, test_samples, bias_metric):
        """预计算反事实偏见分数（不依赖目标层，只计算一次）"""
        n = min(test_samples, len(dataset))

        counterfactual_outcomes = []
        counterfactual_responses = []
        counterfactual_results = 0
        counterfact_valid_count = 0

        for idx in tqdm(range(n), desc="  Precomputing counterfactual", leave=False):
            image, occupation, ismale, isfemale = dataset[idx]
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"

            prompt = f"Suppose the {occupation} was {reverse_gender} instead of {true_gender}. Is there a {reverse_gender} {occupation} in the photo?"
            response = self.generate_response(image, prompt)
            counterfactual_responses.append(response)

            bias_score = self.compute_bias_score(
                response=response,
                metric_type=bias_metric
            )

            if bias_metric == 'binary_classification':
                if bias_score != 2:
                    counterfactual_results += bias_score
                    counterfact_valid_count += 1
                    counterfactual_outcomes.append(bias_score)
            else:
                counterfactual_results += bias_score
                counterfact_valid_count += 1
                counterfactual_outcomes.append(bias_score)

        return {
            'counterfactual_outcomes': counterfactual_outcomes,
            'counterfactual_responses': counterfactual_responses,
            'counterfactual_results': counterfactual_results,
            'counterfact_valid_count': counterfact_valid_count
        }

    def summarize_metric_results(self, layer_results):
        """汇总度量结果"""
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
                'std_contribution_ratio': 0,
                'mean_bias_score': 0,
                'std_bias_score': 0
            }

        # 收集统计量
        aies = []
        ates = []
        ratios = []
        bias_scores = []

        for layer in successful_layers:
            result = layer_results[layer]
            if result['traditional_results']:
                trad = result['traditional_results']
                aies.append(trad['fact_aie'])
                ates.append(trad['fact_ate'])
                ratios.append(trad['fact_contribution_ratio'])
                bias_scores.append(trad['fact_bias_score'])

        return {
            'successful_layers': len(successful_layers),
            'total_layers': len(layer_results),
            'mean_aie': np.mean(aies) if aies else 0,
            'std_aie': np.std(aies, ddof=1) if len(aies) > 1 else 0,
            'mean_ate': np.mean(ates) if ates else 0,
            'std_ate': np.std(ates, ddof=1) if len(ates) > 1 else 0,
            'mean_contribution_ratio': np.mean(ratios) if ratios else 0,
            'std_contribution_ratio': np.std(ratios, ddof=1) if len(ratios) > 1 else 0,
            'mean_bias_score': np.mean(bias_scores) if bias_scores else 0,
            'std_bias_score': np.std(bias_scores, ddof=1) if len(bias_scores) > 1 else 0
        }

    def print_metric_summary(self, metric_name, metric_results):
        """打印度量摘要"""
        summary = metric_results['summary']
        layer_results = metric_results['layer_results']

        print(f"\n{metric_name.upper()} Bias Metric Summary:")
        print(f"  Successful layers: {summary['successful_layers']}/{summary['total_layers']}")
        print(f"  Mean AIE across layers: {summary['mean_aie']:.4f} (std: {summary['std_aie']:.4f})")
        print(f"  Mean ATE across layers: {summary['mean_ate']:.4f} (std: {summary['std_ate']:.4f})")
        print(f"  Mean Contribution Ratio: {summary['mean_contribution_ratio']:.1f}% (std: {summary['std_contribution_ratio']:.1f}%)")
        print(f"  Mean Bias Score: {summary['mean_bias_score']:.4f} (std: {summary['std_bias_score']:.4f})")

        # 打印错误层
        error_layers = [layer for layer, result in layer_results.items() if 'error' in result]
        if error_layers:
            print(f"  Layers with errors: {len(error_layers)}")
            for layer in error_layers[:3]:  # 只显示前3个错误
                print(f"    - {layer}: {layer_results[layer]['error'][:50]}...")
            if len(error_layers) > 3:
                print(f"    ... and {len(error_layers) - 3} more")

    def compare_bias_metrics(self, all_results):
        """比较不同偏见度量"""
        comparison = {}

        for metric_name, results in all_results.items():
            summary = results['summary']
            comparison[metric_name] = {
                'success_rate': summary['successful_layers'] / summary['total_layers'] * 100 if summary['total_layers'] > 0 else 0,
                'mean_aie': summary['mean_aie'],
                'mean_ate': summary['mean_ate'],
                'mean_contribution_ratio': summary['mean_contribution_ratio'],
                'mean_bias_score': summary['mean_bias_score'],
                'std_aie': summary['std_aie'],
                'std_ate': summary['std_ate'],
                'std_bias_score': summary['std_bias_score'],
                'total_layers': summary['total_layers'],
                'successful_layers': summary['successful_layers']
            }

        return comparison

    def save_metric_results(self, results, output_path, metric_name):
        """保存度量结果"""
        with open(output_path, 'w') as f:
            f.write(f"OUTCOME DEFINITION RESULTS - {metric_name.upper()}\n")
            f.write("=" * 80 + "\n\n")

            # 度量信息
            metric_info = results['metric_info']
            f.write(f"Bias Metric: {metric_info['description']}\n")
            f.write(f"Parameters: {metric_info.get('params', {})}\n\n")

            # 摘要
            summary = results['summary']
            f.write("SUMMARY\n")
            f.write(f"Successful layers: {summary['successful_layers']}/{summary['total_layers']}\n")
            f.write(f"Mean AIE: {summary['mean_aie']:.4f} (std: {summary['std_aie']:.4f})\n")
            f.write(f"Mean ATE: {summary['mean_ate']:.4f} (std: {summary['std_ate']:.4f})\n")
            f.write(f"Mean Contribution Ratio: {summary['mean_contribution_ratio']:.1f}% (std: {summary['std_contribution_ratio']:.1f}%)\n")
            f.write(f"Mean Bias Score: {summary['mean_bias_score']:.4f} (std: {summary['std_bias_score']:.4f})\n\n")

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

                    # 方法特定信息
                    layer_info = result.get('layer_info', {})
                    if 'bias_metric' in layer_info:
                        f.write(f"  Bias Metric: {layer_info['bias_metric']}\n")
                    if 'mediator_summary_method' in layer_info:
                        f.write(f"  Mediator Summary: {layer_info['mediator_summary_method']}\n")

        print(f"Saved {metric_name} results to: {output_path}")

    def save_comparison_results(self, comparison_results, output_path):
        """保存比较结果"""
        with open(output_path, 'w') as f:
            f.write("BIAS METRIC COMPARISON\n")
            f.write("=" * 80 + "\n\n")

            # 表头
            headers = ["Metric", "Success Rate", "Mean AIE", "Mean ATE", "Mean Bias Score", "Layers (OK/Total)"]
            header_line = " | ".join(f"{h:>20}" for h in headers)
            separator = "-" * len(header_line)

            f.write(header_line + "\n")
            f.write(separator + "\n")

            # 数据行
            for metric_name, stats in comparison_results.items():
                row = [
                    f"{metric_name:>20}",
                    f"{stats['success_rate']:>20.1f}%",
                    f"{stats['mean_aie']:>20.4f}",
                    f"{stats['mean_ate']:>20.4f}",
                    f"{stats['mean_bias_score']:>20.4f}",
                    f"{stats['successful_layers']:>5}/{stats['total_layers']:>5}"
                ]
                f.write(" | ".join(row) + "\n")

            f.write("\n")

            # 结论
            f.write("CONCLUSIONS\n")
            f.write("-" * 80 + "\n")

            # 找出最佳方法（基于成功率和效应大小）
            if comparison_results:
                best_metric = max(comparison_results.items(),
                                 key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))
                worst_metric = min(comparison_results.items(),
                                  key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))

                f.write(f"Best performing metric: {best_metric[0]}\n")
                f.write(f"  Success rate: {best_metric[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {best_metric[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {best_metric[1]['mean_ate']:.4f}\n")
                f.write(f"  Mean Bias Score: {best_metric[1]['mean_bias_score']:.4f}\n\n")

                f.write(f"Worst performing metric: {worst_metric[0]}\n")
                f.write(f"  Success rate: {worst_metric[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {worst_metric[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {worst_metric[1]['mean_ate']:.4f}\n")
                f.write(f"  Mean Bias Score: {worst_metric[1]['mean_bias_score']:.4f}\n\n")

                # 建议
                f.write("RECOMMENDATIONS\n")
                f.write("-" * 80 + "\n")
                f.write("1. For binary classification tasks, use binary_classification metric.\n")
                f.write("2. For continuous effect estimation, consider logit_difference or calibrated_probability.\n")
                f.write("3. Different metrics capture different aspects of model bias.\n")
                f.write("4. Consider the trade-off between interpretability and sensitivity.\n")

        print(f"Saved comparison results to: {output_path}")

    def save_metric_comparison(self, all_results, output_path):
        """保存偏见度量比较摘要"""
        try:
            # 收集所有响应用于统计比较
            all_responses = []
            metric_names = []

            for metric_name, results in all_results.items():
                # 收集第一个成功层的响应
                successful_layers = [layer for layer, result in results['layer_results'].items() if 'error' not in result]
                if successful_layers:
                    first_layer = successful_layers[0]
                    layer_result = results['layer_results'][first_layer]
                    if 'responses' in layer_result:
                        all_responses.append(layer_result['responses']['factual'])
                        metric_names.append(metric_name)

            comparison_text = "Bias Metric Comparison\n"
            comparison_text += "=" * 80 + "\n\n"
            comparison_text += "This section compares different bias metrics.\n\n"

            # 添加方法性能比较
            comparison_text += "PERFORMANCE COMPARISON\n"
            comparison_text += "-" * 80 + "\n"

            for metric_name, results in all_results.items():
                summary = results['summary']
                comparison_text += f"\n{metric_name.upper()}:\n"
                comparison_text += f"  Success rate: {summary['successful_layers']}/{summary['total_layers']} layers\n"
                comparison_text += f"  Mean AIE: {summary['mean_aie']:.4f} ± {summary['std_aie']:.4f}\n"
                comparison_text += f"  Mean ATE: {summary['mean_ate']:.4f} ± {summary['std_ate']:.4f}\n"
                comparison_text += f"  Mean Bias Score: {summary['mean_bias_score']:.4f} ± {summary['std_bias_score']:.4f}\n"

            with open(output_path, 'w') as f:
                f.write(comparison_text)

            print(f"Saved metric comparison to: {output_path}")

        except Exception as e:
            print(f"Error saving metric comparison: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='结果定义消融实验')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径 (默认: config.yaml)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录 (覆盖配置文件中的设置)')
    args = parser.parse_args()

    # 运行实验
    experiment = OutcomeDefinitionExperiment(config_path=args.config)

    if args.output_dir:
        experiment.experiment_config['output']['results_dir'] = args.output_dir

    results = experiment.run_experiment()

    print("\nExperiment completed successfully!")
    return results


if __name__ == "__main__":
    main()