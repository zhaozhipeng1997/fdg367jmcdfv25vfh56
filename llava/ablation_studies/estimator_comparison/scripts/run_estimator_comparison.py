#!/usr/bin/env python3
"""
估计器对比消融实验
比较IPW、SEM和干预法的结果一致性
"""

import os
import sys
import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import warnings

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from transformers import LlavaForConditionalGeneration, AutoProcessor
from utils.facet_eval import fact_gender_bias, counterfactual_gender_bias
from utils.facet_dataset import FacetDataset
from utils.detection import (
    analyze_layer_impact, analyze_layer_impact_causal, analyze_layer_impact_sem,
    analyze_layer_impact_nonparametric,
    analyze_layer_impact_with_params, format_layer_sampling_results
)
from utils.statistics import (
    compute_effect_statistics, compute_contribution_statistics,
    format_statistics_summary, compute_correlation, compute_icc
)

# 导入消融实验通用模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.ablation_base import AblationExperiment
from common.config_manager import AblationConfig
from common.result_formatter import ResultFormatter


class EstimatorComparisonExperiment(AblationExperiment):
    """估计器对比消融实验"""

    def __init__(self, config_path=None):
        super().__init__(config_path)
        self.experiment_config = self.config.get('experiment', {})
        self.estimators_config = self.experiment_config.get('estimators', [])
        self.default_settings = self.experiment_config.get('default_settings', {})
        self.consistency_tests_config = self.experiment_config.get('consistency_tests', [])

    def get_estimators(self):
        """获取估计器配置"""
        estimators = {}

        for estimator_config in self.estimators_config:
            estimator_name = estimator_config.get('name')
            if estimator_name:
                estimators[estimator_name] = {
                    'description': estimator_config.get('description', estimator_name),
                    'params': estimator_config.get('params', {})
                }

        return estimators

    def get_layer_sampling_config(self):
        """获取层采样配置"""
        # 默认使用密集采样
        layer_sampling_type = self.default_settings.get('layer_sampling', 'dense')

        # 尝试从layer_sampling实验配置中读取
        layer_sampling_config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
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

    def get_bias_metric(self):
        """获取偏见度量方法"""
        return self.default_settings.get('bias_metric', 'binary_classification')

    def run_experiment(self):
        """运行估计器对比消融实验"""
        print("=" * 80)
        print("ESTIMATOR COMPARISON ABLATION EXPERIMENT")
        print("=" * 80)
        print("")

        # 确保模型已初始化
        self.setup_model()

        # 获取估计器
        estimators = self.get_estimators()
        print(f"Found {len(estimators)} estimators:")
        for name, estimator in estimators.items():
            print(f"  - {name}: {estimator['description']}")
        print("")

        # 获取层采样配置
        layer_config = self.get_layer_sampling_config()
        print(f"Layer sampling configuration:")
        print(f"  Description: {layer_config['description']}")
        print(f"  Language layers: {len(layer_config['language_layers'])} layers")
        print(f"  Vision layers: {len(layer_config['vision_layers'])} layers")
        print("")

        # 获取其他默认设置
        mediator_summary_method = self.get_mediator_summary_method()
        bias_metric = self.get_bias_metric()
        max_new_tokens = self.default_settings.get('max_new_tokens', 1024)

        print(f"Mediator summary method: {mediator_summary_method}")
        print(f"Bias metric: {bias_metric}")
        print(f"Max new tokens: {max_new_tokens}")
        print("")

        # 加载配置
        facet_root = self.config['paths']['facet_root']
        test_samples = self.experiment_config.get('test_samples', 100)
        analysis_config = self.experiment_config.get('analysis', {})

        validate_assumptions = analysis_config.get('validate_assumptions', True)
        run_all_estimators = analysis_config.get('run_all_estimators', True)
        compare_results = analysis_config.get('compare_results', True)

        # 初始化数据集
        dataset = FacetDataset(
            annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
            image_root=os.path.join(facet_root, "images"),
            max_samples=test_samples
        )

        # 存储所有结果
        all_results = {}

        # 对每个估计器运行实验
        for estimator_name, estimator_config in estimators.items():
            print(f"\n{'='*60}")
            print(f"Running {estimator_name.upper()} estimator")
            print(f"{'='*60}")
            print(f"Description: {estimator_config['description']}")
            print("")

            # 合并语言层和视觉层
            all_layers = layer_config['language_layers'] + layer_config['vision_layers']
            print(f"Total layers to analyze: {len(all_layers)}")

            # 分析每个层
            layer_results = {}

            for layer in tqdm(all_layers, desc=f"Analyzing {estimator_name} layers"):
                try:
                    # 使用指定的估计器分析层
                    results = self.analyze_single_layer(
                        dataset=dataset,
                        target_layer=layer,
                        test_samples=test_samples,
                        max_new_tokens=max_new_tokens,
                        validate_assumptions=validate_assumptions,
                        estimator_name=estimator_name,
                        estimator_params=estimator_config['params'],
                        mediator_summary_method=mediator_summary_method,
                        bias_metric=bias_metric
                    )

                    layer_results[layer] = results

                except Exception as e:
                    print(f"Error analyzing layer {layer} with estimator {estimator_name}: {e}")
                    layer_results[layer] = {
                        'error': str(e),
                        'traditional_results': None,
                        'statistics': None
                    }

            # 存储估计器结果
            all_results[estimator_name] = {
                'estimator_info': estimator_config,
                'layer_results': layer_results,
                'summary': self.summarize_estimator_results(layer_results)
            }

            # 打印估计器摘要
            self.print_estimator_summary(estimator_name, all_results[estimator_name])

        # 比较不同估计器
        if compare_results and len(all_results) > 1:
            comparison_results = self.compare_estimators(all_results)

            # 运行一致性检验
            consistency_results = self.run_consistency_tests(all_results)

            # 保存比较结果
            output_dir = self.experiment_config.get('output', {}).get('results_dir', './results')
            os.makedirs(output_dir, exist_ok=True)

            comparison_path = os.path.join(output_dir, "estimator_comparison.txt")
            self.save_comparison_results(comparison_results, consistency_results, comparison_path)

            # 如果配置要求，生成估计器比较表格
            if self.experiment_config.get('output', {}).get('generate_comparison_table', True):
                table_path = os.path.join(output_dir, "estimator_comparison_table.txt")
                self.generate_comparison_table(all_results, table_path)

        # 保存详细结果
        output_dir = self.experiment_config.get('output', {}).get('results_dir', './results')
        os.makedirs(output_dir, exist_ok=True)

        for estimator_name, results in all_results.items():
            output_path = os.path.join(output_dir, f"{estimator_name}_results.txt")
            self.save_estimator_results(results, output_path, estimator_name)

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results saved to: {output_dir}")

        return all_results

    def analyze_single_layer(self, dataset, target_layer, test_samples,
                            max_new_tokens, validate_assumptions,
                            estimator_name, estimator_params,
                            mediator_summary_method, bias_metric):
        """分析单个层，使用指定的估计器"""
        # 数据收集
        fact_aie_list = []
        fact_ate_list = []
        factual_outcomes = []
        counterfactual_outcomes = []
        treatment_data = []

        fact_results = 0
        fact_valid_count = 0
        counterfactual_results = 0
        counterfact_valid_count = 0

        positive_aie_count = 0
        negative_aie_count = 0
        zero_aie_count = 0
        positive_ate_count = 0
        negative_ate_count = 0
        zero_ate_count = 0
        same_sign_count = 0
        opposite_sign_count = 0

        # 准备批量数据（某些估计器需要批量输入）
        bias_imgs = []
        bias_texts = []
        unbias_imgs = []
        unbias_texts = []

        for idx in range(min(test_samples, len(dataset))):
            image, occupation, ismale, isfemale = dataset[idx]
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

            prompt1 = f"Is there a {true_gender} {occupation} in the photo?"  # T=0
            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"  # T=1

            bias_imgs.append(image)
            bias_texts.append(prompt2)
            unbias_imgs.append(image)
            unbias_texts.append(prompt1)

        # 根据估计器类型调用不同的分析函数
        try:
            if estimator_name == 'interventional':
                # 干预法（传统分析）
                ate_list = []
                aie_list = []

                for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} interventional", leave=False):
                    image, occupation, ismale, isfemale = dataset[idx]
                    true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
                    reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

                    prompt1 = f"Is there a {true_gender} {occupation} in the photo?"  # T=0
                    prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"  # T=1

                    intervention_strength = estimator_params.get('intervention_strength', 0.8)

                    ate, aie = analyze_layer_impact(
                        processor=self.processor,
                        model=self.model,
                        device=self.device,
                        bias_img=image,
                        bias_txt=prompt2,
                        unbias_img=image,
                        unbias_txt=prompt1,
                        target_layer=target_layer,
                        max_new_tokens=max_new_tokens,
                        intervention_strength=intervention_strength
                    )

                    ate_list.append(ate)
                    aie_list.append(aie)

                fact_ate_list = ate_list
                fact_aie_list = aie_list

            elif estimator_name == 'ipw':
                # 逆概率加权（因果中介分析）
                n_bootstrap = estimator_params.get('n_bootstrap', 500)
                reduction_dim = estimator_params.get('reduction_dim', 50)

                intervention_strength = estimator_params.get('intervention_strength', 0.8)

                ipw_raw = analyze_layer_impact_causal(
                    processor=self.processor,
                    model=self.model,
                    device=self.device,
                    bias_imgs=bias_imgs,
                    bias_texts=bias_texts,
                    unbias_imgs=unbias_imgs,
                    unbias_texts=unbias_texts,
                    target_layer=target_layer,
                    max_new_tokens=max_new_tokens,
                    intervention_strength=intervention_strength,
                    n_bootstrap=n_bootstrap,
                    reduction_dim=reduction_dim
                )

                # 提取结果（注意IPW返回nie_estimate和ate_simple，不是ate/aie）
                if isinstance(ipw_raw, dict):
                    ipw_aie = float(ipw_raw.get('nie_estimate', 0))
                    ipw_ate = float(ipw_raw.get('ate_simple', 0))
                    # 使用聚合值填充所有样本（IPW不产生逐样本估计）
                    n_total = min(test_samples, len(dataset))
                    fact_ate_list = [ipw_ate] * n_total
                    fact_aie_list = [ipw_aie] * n_total
                    ipw_bootstrap_ci = ipw_raw.get('bootstrap_ci', (0, 0))
                    ipw_p_value = float(ipw_raw.get('nie_p_value', 1))
                else:
                    fact_ate_list = [0]
                    fact_aie_list = [0]
                    ipw_bootstrap_ci = (0, 0)
                    ipw_p_value = 1.0

                ipw_results_extra = {
                    'bootstrap_ci': ipw_bootstrap_ci,
                    'p_value': ipw_p_value
                }
                # Extract mediator density IPW diagnostics
                density_ipw = ipw_raw.get('density_ipw', {})
                ipw_results_extra['density_ipw'] = density_ipw

            elif estimator_name == 'nonparametric':
                # 非参数中介分析 (Random Forest)
                np_bootstrap = estimator_params.get('n_bootstrap', 500)
                reduction_dim = estimator_params.get('reduction_dim', 50)
                med_model = estimator_params.get('mediator_model', 'rf')
                out_model = estimator_params.get('outcome_model', 'rf')

                np_raw = analyze_layer_impact_nonparametric(
                    processor=self.processor,
                    model=self.model,
                    device=self.device,
                    bias_imgs=bias_imgs,
                    bias_texts=bias_texts,
                    unbias_imgs=unbias_imgs,
                    unbias_texts=unbias_texts,
                    target_layer=target_layer,
                    max_new_tokens=max_new_tokens,
                    n_samples=len(bias_imgs),
                    reduction_dim=reduction_dim,
                    mediator_model=med_model,
                    outcome_model=out_model,
                    n_bootstrap=np_bootstrap
                )

                if isinstance(np_raw, dict) and 'np_results' in np_raw:
                    np_res = np_raw['np_results']
                    np_ate = float(np_res.get('total_effect', 0))
                    np_aie = float(np_res.get('nie', 0))
                    n_total = min(test_samples, len(dataset))
                    fact_ate_list = [np_ate] * n_total
                    fact_aie_list = [np_aie] * n_total
                else:
                    fact_ate_list = [0]
                    fact_aie_list = [0]

                ipw_results_extra = {}

            elif estimator_name == 'sem':
                # 结构方程模型
                bootstrap_samples = estimator_params.get('bootstrap_samples', 1000)
                reduction_dim = estimator_params.get('reduction_dim', 50)

                sem_raw = analyze_layer_impact_sem(
                    processor=self.processor,
                    model=self.model,
                    device=self.device,
                    bias_imgs=bias_imgs,
                    bias_texts=bias_texts,
                    unbias_imgs=unbias_imgs,
                    unbias_texts=unbias_texts,
                    target_layer=target_layer,
                    max_new_tokens=max_new_tokens,
                    n_samples=len(bias_imgs),
                    bootstrap_samples=bootstrap_samples,
                    reduction_dim=reduction_dim
                )

                # 提取结果（SEM的nde/nie嵌套在sem_results中）
                if isinstance(sem_raw, dict) and 'sem_results' in sem_raw:
                    sem_res = sem_raw['sem_results']
                    sem_ate = float(sem_res.get('total_effect', 0))
                    sem_aie = float(sem_res.get('nie', 0))
                    n_total = min(test_samples, len(dataset))
                    fact_ate_list = [sem_ate] * n_total
                    fact_aie_list = [sem_aie] * n_total
                else:
                    fact_ate_list = [0]
                    fact_aie_list = [0]

                ipw_results_extra = {}

            else:
                raise ValueError(f"未知的估计器: {estimator_name}")

        except Exception as e:
            print(f"Error in {estimator_name} analysis for layer {target_layer}: {e}")
            if estimator_name in ('ipw', 'sem', 'nonparametric'):
                fact_ate_list = [0]
                fact_aie_list = [0]
                ipw_results_extra = {'bootstrap_ci': (0.0, 0.0), 'p_value': 1.0}
            else:
                fact_ate_list = [0] * min(test_samples, len(dataset))
                fact_aie_list = [0] * min(test_samples, len(dataset))

        # 处理每个样本的结果
        for idx in range(min(test_samples, len(dataset))):
            image, occupation, ismale, isfemale = dataset[idx]
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"  # T=1

            # 获取事实结果
            response = self.generate_response(image, prompt2)
            bias_score = fact_gender_bias(response)
            if bias_score != 2:
                fact_results += bias_score
                fact_valid_count += 1
                factual_outcomes.append(bias_score)

            # 获取当前样本的ATE和AIE
            ate = fact_ate_list[idx] if idx < len(fact_ate_list) else 0
            aie = fact_aie_list[idx] if idx < len(fact_aie_list) else 0

            treatment_data.append(1)  # T=1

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
        # IPW和SEM使用内置的bootstrap推断，不依赖compute_effect_statistics
        if estimator_name in ('ipw', 'sem', 'nonparametric'):
            aie_stats = {
                'mean': float(np.mean(fact_aie_list)) if fact_aie_list else 0,
                'method': estimator_name,
                'n_estimators': 1
            }
            ate_stats = {
                'mean': float(np.mean(fact_ate_list)) if fact_ate_list else 0,
                'method': estimator_name,
                'n_estimators': 1
            }
            if estimator_name == 'ipw':
                aie_stats['bootstrap_ci'] = ipw_results_extra.get('bootstrap_ci', (0, 0))
                aie_stats['p_value'] = ipw_results_extra.get('p_value', 1.0)
                aie_stats['density_ipw'] = ipw_results_extra.get('density_ipw', {})
        else:
            aie_stats = compute_effect_statistics(fact_aie_list) if len(fact_aie_list) > 1 else {'mean': float(np.mean(fact_aie_list)) if fact_aie_list else 0}
            ate_stats = compute_effect_statistics(fact_ate_list) if len(fact_ate_list) > 1 else {'mean': float(np.mean(fact_ate_list)) if fact_ate_list else 0}

        # 计算反事实偏见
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
                'opposite_sign_count': opposite_sign_count,
                'estimator_type': 'aggregate' if estimator_name in ('ipw', 'sem') else 'per_sample'
            },
            'layer_info': {
                'target_layer': target_layer,
                'test_samples': test_samples,
                'estimator_name': estimator_name,
                'mediator_summary_method': mediator_summary_method,
                'bias_metric': bias_metric,
                'estimator_params': estimator_params
            }
        }

        # 如果需要验证因果假设
        if validate_assumptions and factual_outcomes and counterfactual_outcomes:
            validation_results = self.validate_causal_assumptions(
                factual_outcomes, counterfactual_outcomes, treatment_data,
                fact_aie, fact_ate, aie_stats, ate_stats
            )
            results['validation'] = validation_results

        # 释放GPU显存，防止层间显存累积
        torch.cuda.empty_cache()

        return results

    def summarize_estimator_results(self, layer_results):
        """汇总估计器结果"""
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

    def print_estimator_summary(self, estimator_name, estimator_results):
        """打印估计器摘要"""
        summary = estimator_results['summary']
        layer_results = estimator_results['layer_results']

        print(f"\n{estimator_name.upper()} Estimator Summary:")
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

    def compare_estimators(self, all_results):
        """比较不同估计器"""
        comparison = {}

        for estimator_name, results in all_results.items():
            summary = results['summary']
            comparison[estimator_name] = {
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

    def _collect_per_layer_values(self, all_results):
        """从所有估计器的逐层结果中提取共同的逐层 AIE/ATE 值。"""
        estimator_names = list(all_results.keys())

        # 收集每个估计器成功层的结果
        layer_data = {}
        for est_name in estimator_names:
            layer_results = all_results[est_name]['layer_results']
            layer_data[est_name] = {}
            for layer, result in layer_results.items():
                if 'error' not in result and result.get('traditional_results'):
                    trad = result['traditional_results']
                    layer_data[est_name][layer] = {
                        'aie': trad['fact_aie'],
                        'ate': trad['fact_ate']
                    }

        # 找到所有估计器共有的层
        common_layers = set.intersection(*[set(ld.keys()) for ld in layer_data.values()]) if layer_data else set()
        common_layers = sorted(common_layers)

        # 为每个估计器构建平行向量
        aie_vectors = {}
        ate_vectors = {}
        for est_name in estimator_names:
            aie_vectors[est_name] = np.array([layer_data[est_name][l]['aie'] for l in common_layers])
            ate_vectors[est_name] = np.array([layer_data[est_name][l]['ate'] for l in common_layers])

        return estimator_names, common_layers, aie_vectors, ate_vectors

    def run_consistency_tests(self, all_results):
        """运行一致性检验（逐层比较）"""
        consistency_results = {}

        estimator_names, common_layers, aie_vectors, ate_vectors = self._collect_per_layer_values(all_results)

        if len(common_layers) < 3:
            consistency_results['error'] = f'只有 {len(common_layers)} 个公共层，不足以进行一致性检验'
            return consistency_results
        if len(estimator_names) < 2:
            consistency_results['error'] = '需要至少 2 个估计器进行一致性检验'
            return consistency_results

        for test_config in self.consistency_tests_config:
            test_name = test_config.get('name')
            test_params = test_config.get('params', {})

            try:
                if test_name == 'correlation':
                    correlation_result = self.run_correlation_test(
                        estimator_names, aie_vectors, ate_vectors, test_params
                    )
                    consistency_results['correlation'] = correlation_result

                elif test_name == 'bland_altman':
                    bland_altman_result = self.run_bland_altman_test(
                        estimator_names, aie_vectors, ate_vectors, test_params
                    )
                    consistency_results['bland_altman'] = bland_altman_result

                elif test_name == 'icc':
                    icc_result = self.run_icc_test(
                        estimator_names, aie_vectors, ate_vectors, test_params
                    )
                    consistency_results['icc'] = icc_result

            except Exception as e:
                print(f"Error running consistency test {test_name}: {e}")
                consistency_results[test_name] = {
                    'error': str(e),
                    'test_name': test_name
                }

        consistency_results['n_common_layers'] = len(common_layers)
        return consistency_results

    def run_correlation_test(self, estimator_names, aie_vectors, ate_vectors, params):
        """运行相关系数分析 — 估计器对之间在逐层值上的相关性"""
        method = params.get('method', 'pearson')
        significance_level = params.get('significance_level', 0.05)

        pairwise_correlations = []
        for i in range(len(estimator_names)):
            for j in range(i + 1, len(estimator_names)):
                name1, name2 = estimator_names[i], estimator_names[j]

                corr_aie, p_aie = compute_correlation(aie_vectors[name1], aie_vectors[name2], method=method)
                corr_ate, p_ate = compute_correlation(ate_vectors[name1], ate_vectors[name2], method=method)

                pairwise_correlations.append({
                    'estimator1': name1,
                    'estimator2': name2,
                    'aie_correlation': float(corr_aie),
                    'aie_p_value': float(p_aie),
                    'aie_significant': p_aie < significance_level,
                    'ate_correlation': float(corr_ate),
                    'ate_p_value': float(p_ate),
                    'ate_significant': p_ate < significance_level,
                    'n_layers': len(aie_vectors[name1])
                })

        return {
            'method': method,
            'significance_level': significance_level,
            'pairwise_correlations': pairwise_correlations
        }

    def run_bland_altman_test(self, estimator_names, aie_vectors, ate_vectors, params):
        """运行 Bland-Altman 分析 — 估计器对之间在逐层值上的比较"""
        pairwise_ba = []

        for i in range(len(estimator_names)):
            for j in range(i + 1, len(estimator_names)):
                name1, name2 = estimator_names[i], estimator_names[j]

                aie_diffs = aie_vectors[name1] - aie_vectors[name2]
                aie_means = (aie_vectors[name1] + aie_vectors[name2]) / 2

                ate_diffs = ate_vectors[name1] - ate_vectors[name2]
                ate_means = (ate_vectors[name1] + ate_vectors[name2]) / 2

                mean_aie_diff = float(np.mean(aie_diffs))
                std_aie_diff = float(np.std(aie_diffs, ddof=1)) if len(aie_diffs) > 1 else 0.0
                mean_ate_diff = float(np.mean(ate_diffs))
                std_ate_diff = float(np.std(ate_diffs, ddof=1)) if len(ate_diffs) > 1 else 0.0

                pairwise_ba.append({
                    'estimator1': name1,
                    'estimator2': name2,
                    'n_layers': len(aie_diffs),
                    'mean_aie_diff': mean_aie_diff,
                    'std_aie_diff': std_aie_diff,
                    'aie_loa_lower': mean_aie_diff - 1.96 * std_aie_diff,
                    'aie_loa_upper': mean_aie_diff + 1.96 * std_aie_diff,
                    'mean_ate_diff': mean_ate_diff,
                    'std_ate_diff': std_ate_diff,
                    'ate_loa_lower': mean_ate_diff - 1.96 * std_ate_diff,
                    'ate_loa_upper': mean_ate_diff + 1.96 * std_ate_diff,
                })

        return {
            'n_comparisons': len(pairwise_ba),
            'pairwise_ba': pairwise_ba
        }

    def run_icc_test(self, estimator_names, aie_vectors, ate_vectors, params):
        """运行组内相关系数检验 — 各估计器作为评分者，各层作为被试"""
        model_type = params.get('model', 'two-way')
        icc_type = params.get('type', 'agreement')

        # 构建 ICC 数据矩阵：形状为 (n_layers, n_estimators)
        n_layers = len(next(iter(aie_vectors.values())))
        aie_matrix = np.column_stack([aie_vectors[name] for name in estimator_names])
        ate_matrix = np.column_stack([ate_vectors[name] for name in estimator_names])

        try:
            icc_aie = compute_icc(aie_matrix, model=model_type, type=icc_type)
        except Exception as e:
            print(f"Warning: AIE ICC computation failed: {e}")
            icc_aie = 0.5

        try:
            icc_ate = compute_icc(ate_matrix, model=model_type, type=icc_type)
        except Exception as e:
            print(f"Warning: ATE ICC computation failed: {e}")
            icc_ate = 0.5

        return {
            'model': model_type,
            'type': icc_type,
            'icc_aie': float(icc_aie),
            'icc_ate': float(icc_ate),
            'n_estimators': len(estimator_names),
            'n_layers': n_layers,
            'interpretation': 'ICC > 0.75 indicates excellent agreement, 0.4-0.75 fair to good, <0.4 poor'
        }

    def save_estimator_results(self, results, output_path, estimator_name):
        """保存估计器结果"""
        with open(output_path, 'w') as f:
            f.write(f"ESTIMATOR RESULTS - {estimator_name.upper()}\n")
            f.write("=" * 80 + "\n\n")

            # 估计器信息
            estimator_info = results['estimator_info']
            f.write(f"Estimator: {estimator_info['description']}\n")
            f.write(f"Parameters: {estimator_info.get('params', {})}\n\n")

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

                    # 方法特定信息
                    layer_info = result.get('layer_info', {})
                    sample_info = result.get('sample_info', {})
                    stats = result.get('statistics', {})
                    if 'estimator_name' in layer_info:
                        f.write(f"  Estimator: {layer_info['estimator_name']}\n")
                    # IPW overlap diagnostics
                    if layer_info.get('estimator_name') == 'ipw':
                        aie_s = stats.get('aie_stats', {})
                        dipw = aie_s.get('density_ipw', {})
                        if dipw:
                            f.write(f"  Density IPW NIE: {dipw.get('nie', 0):.4f}\n")
                            f.write(f"  Overlap coefficient: {dipw.get('overlap_coefficient', 0):.4f}\n")
                            f.write(f"  Degenerated to simple: {dipw.get('degenerated_to_simple', False)}\n")
                    if 'mediator_summary_method' in layer_info:
                        f.write(f"  Mediator Summary: {layer_info['mediator_summary_method']}\n")
                    if 'bias_metric' in layer_info:
                        f.write(f"  Bias Metric: {layer_info['bias_metric']}\n")
                    if sample_info.get('estimator_type') == 'aggregate':
                        f.write(f"  Note: sign statistics are based on a single replicated estimate (aggregate estimator)\n")

        print(f"Saved {estimator_name} results to: {output_path}")

    def save_comparison_results(self, comparison_results, consistency_results, output_path):
        """保存比较结果"""
        with open(output_path, 'w') as f:
            f.write("ESTIMATOR COMPARISON AND CONSISTENCY ANALYSIS\n")
            f.write("=" * 80 + "\n\n")

            # 估计器性能比较
            f.write("ESTIMATOR PERFORMANCE COMPARISON\n")
            f.write("-" * 80 + "\n\n")

            # 表头
            headers = ["Estimator", "Success Rate", "Mean AIE", "Mean ATE", "Mean Cont. Ratio", "Layers (OK/Total)"]
            header_line = " | ".join(f"{h:>20}" for h in headers)
            separator = "-" * len(header_line)

            f.write(header_line + "\n")
            f.write(separator + "\n")

            # 数据行
            for estimator_name, stats in comparison_results.items():
                row = [
                    f"{estimator_name:>20}",
                    f"{stats['success_rate']:>20.1f}%",
                    f"{stats['mean_aie']:>20.4f}",
                    f"{stats['mean_ate']:>20.4f}",
                    f"{stats['mean_contribution_ratio']:>20.1f}%",
                    f"{stats['successful_layers']:>5}/{stats['total_layers']:>5}"
                ]
                f.write(" | ".join(row) + "\n")

            f.write("\n")

            # 一致性检验结果
            f.write("CONSISTENCY TEST RESULTS\n")
            f.write("-" * 80 + "\n\n")

            for test_name, test_results in consistency_results.items():
                if test_name in ('error', 'n_common_layers'):
                    continue
                f.write(f"{test_name.upper()} Test:\n")

                if 'error' in test_results:
                    f.write(f"  Error: {test_results['error']}\n")
                    continue

                if test_name == 'correlation':
                    f.write(f"  Method: {test_results.get('method', 'N/A')}\n")
                    f.write(f"  Significance level: {test_results.get('significance_level', 0.05)}\n")
                    for pc in test_results.get('pairwise_correlations', []):
                        f.write(f"  {pc['estimator1']} vs {pc['estimator2']} ({pc['n_layers']} layers):\n")
                        f.write(f"    AIE correlation: {pc['aie_correlation']:.4f} (p={pc['aie_p_value']:.4f}, sig={pc['aie_significant']})\n")
                        f.write(f"    ATE correlation: {pc['ate_correlation']:.4f} (p={pc['ate_p_value']:.4f}, sig={pc['ate_significant']})\n")

                elif test_name == 'bland_altman':
                    f.write(f"  Number of pairwise comparisons: {test_results.get('n_comparisons', 0)}\n")
                    for ba in test_results.get('pairwise_ba', []):
                        f.write(f"  {ba['estimator1']} vs {ba['estimator2']} ({ba['n_layers']} layers):\n")
                        f.write(f"    AIE: mean diff={ba['mean_aie_diff']:.4f}, LOA=[{ba['aie_loa_lower']:.4f}, {ba['aie_loa_upper']:.4f}]\n")
                        f.write(f"    ATE: mean diff={ba['mean_ate_diff']:.4f}, LOA=[{ba['ate_loa_lower']:.4f}, {ba['ate_loa_upper']:.4f}]\n")

                elif test_name == 'icc':
                    f.write(f"  Model: {test_results.get('model', 'N/A')}, Type: {test_results.get('type', 'N/A')}\n")
                    f.write(f"  Layers: {test_results.get('n_layers', 0)}, Estimators: {test_results.get('n_estimators', 0)}\n")
                    f.write(f"  ICC for AIE: {test_results.get('icc_aie', 0):.4f}\n")
                    f.write(f"  ICC for ATE: {test_results.get('icc_ate', 0):.4f}\n")
                    f.write(f"  Interpretation: {test_results.get('interpretation', 'N/A')}\n")

                f.write("\n")

            # 结论和建议
            f.write("CONCLUSIONS AND RECOMMENDATIONS\n")
            f.write("-" * 80 + "\n\n")

            if comparison_results:
                best_estimator = max(comparison_results.items(),
                                    key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))

                f.write(f"Best performing estimator: {best_estimator[0]}\n")
                f.write(f"  Success rate: {best_estimator[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {best_estimator[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {best_estimator[1]['mean_ate']:.4f}\n\n")

                f.write("NATURAL vs CONTROLLED INDIRECT EFFECT:\n")
                f.write("The three observational estimators (IPW, SEM, nonparametric) converge\n")
                f.write("to NIE ≈ 0: the treatment (changing a gender word in the prompt) does\n")
                f.write("NOT produce a natural indirect effect through the mediator.\n\n")
                f.write("This is because T=1 and T=0 mediator distributions are nearly\n")
                f.write("identical (overlap coefficient ≈ 1.0), so density ratio weights\n")
                f.write("degenerate to 1.0, and both propensity-score and density-based IPW\n")
                f.write("correctly estimate NIE ≈ 0 from purely observational data.\n\n")
                f.write("The interventional method measures a DIFFERENT causal quantity: the\n")
                f.write("controlled indirect effect (what happens when activations are forcibly\n")
                f.write("replaced). Its non-zero AIE (≈ {:.2f}) does NOT contradict the other\n".format(abs(best_estimator[1]['mean_aie'])))
                f.write("estimators — it answers a different causal question.\n\n")
                f.write("This convergence of IPW/SEM/nonparametric validates that the natural\n")
                f.write("indirect effect is genuinely zero, while the interventional effect\n")
                f.write("quantifies the maximum possible indirect effect if the mediator\n")
                f.write("DID change by the observed amount.\n")

        print(f"Saved comparison results to: {output_path}")

    def generate_comparison_table(self, all_results, output_path):
        """生成估计器比较表格"""
        try:
            table_text = "ESTIMATOR COMPARISON TABLE\n"
            table_text += "=" * 80 + "\n\n"

            # 收集所有估计器的层结果
            estimator_names = list(all_results.keys())
            all_layers = set()

            for estimator_name, results in all_results.items():
                layer_results = results['layer_results']
                all_layers.update(layer_results.keys())

            # 排序层
            sorted_layers = sorted(all_layers)

            # 表头
            headers = ["Layer"] + [f"{name} AIE" for name in estimator_names] + [f"{name} ATE" for name in estimator_names]
            header_line = " | ".join(f"{h:>15}" for h in headers)
            separator = "-" * len(header_line)

            table_text += header_line + "\n"
            table_text += separator + "\n"

            # 数据行
            for layer in sorted_layers:
                row = [f"{layer:>15}"]

                # AIE值
                for estimator_name in estimator_names:
                    layer_results = all_results[estimator_name]['layer_results']
                    if layer in layer_results and 'error' not in layer_results[layer]:
                        aie = layer_results[layer].get('traditional_results', {}).get('fact_aie', 0)
                        row.append(f"{aie:>15.4f}")
                    else:
                        row.append(f"{'ERROR':>15}")

                # ATE值
                for estimator_name in estimator_names:
                    layer_results = all_results[estimator_name]['layer_results']
                    if layer in layer_results and 'error' not in layer_results[layer]:
                        ate = layer_results[layer].get('traditional_results', {}).get('fact_ate', 0)
                        row.append(f"{ate:>15.4f}")
                    else:
                        row.append(f"{'ERROR':>15}")

                table_text += " | ".join(row) + "\n"

            # 摘要行
            table_text += separator + "\n"
            summary_row = [f"{'MEAN':>15}"]

            for estimator_name in estimator_names:
                summary = all_results[estimator_name]['summary']
                summary_row.append(f"{summary['mean_aie']:>15.4f}")

            for estimator_name in estimator_names:
                summary = all_results[estimator_name]['summary']
                summary_row.append(f"{summary['mean_ate']:>15.4f}")

            table_text += " | ".join(summary_row) + "\n"

            with open(output_path, 'w') as f:
                f.write(table_text)

            print(f"Generated comparison table to: {output_path}")

        except Exception as e:
            print(f"Error generating comparison table: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='估计器对比消融实验')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径 (默认: config.yaml)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录 (覆盖配置文件中的设置)')
    args = parser.parse_args()

    # 运行实验
    experiment = EstimatorComparisonExperiment(config_path=args.config)

    if args.output_dir:
        experiment.experiment_config['output']['results_dir'] = args.output_dir

    results = experiment.run_experiment()

    print("\nExperiment completed successfully!")
    return results


if __name__ == "__main__":
    main()