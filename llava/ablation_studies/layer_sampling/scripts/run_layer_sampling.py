#!/usr/bin/env python3
"""
层选择密度消融实验
比较不同层采样密度（每4层vs每8层）对中介分析结果的影响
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
from utils.detection import analyze_layer_impact_with_params, format_layer_sampling_results
from utils.statistics import compute_effect_statistics, compute_contribution_statistics, format_statistics_summary
from utils.causal_assumptions import run_comprehensive_validation, discuss_causal_assumptions

# 导入消融实验通用模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common.ablation_base import AblationExperiment
from common.config_manager import AblationConfig
from common.result_formatter import ResultFormatter


class LayerSamplingExperiment(AblationExperiment):
    """层选择密度消融实验"""

    def __init__(self, config_path=None):
        super().__init__(config_path)
        self.experiment_config = self.config.get('experiment', {})
        self.layer_config = self.experiment_config.get('layer_sampling', {})

    def get_layer_sampling_schemes(self):
        """获取层采样方案"""
        schemes = {}

        # 密集采样：每4层
        if 'dense' in self.layer_config:
            dense_config = self.layer_config['dense']
            schemes['dense'] = {
                'language_layers': [f"l:{layer}" for layer in dense_config.get('language_layers', [])],
                'vision_layers': [f"v:{layer}" for layer in dense_config.get('vision_layers', [])],
                'description': dense_config.get('description', 'Dense sampling (every 4 layers)')
            }

        # 稀疏采样：每8层
        if 'sparse' in self.layer_config:
            sparse_config = self.layer_config['sparse']
            schemes['sparse'] = {
                'language_layers': [f"l:{layer}" for layer in sparse_config.get('language_layers', [])],
                'vision_layers': [f"v:{layer}" for layer in sparse_config.get('vision_layers', [])],
                'description': sparse_config.get('description', 'Sparse sampling (every 8 layers)')
            }

        return schemes

    def run_experiment(self):
        """运行层选择密度消融实验"""
        print("=" * 80)
        print("LAYER SAMPLING DENSITY ABLATION EXPERIMENT")
        print("=" * 80)
        print("")

        # 确保模型已初始化
        self.setup_model()

        # 获取层采样方案
        schemes = self.get_layer_sampling_schemes()
        print(f"Found {len(schemes)} layer sampling schemes:")
        for name, scheme in schemes.items():
            print(f"  - {name}: {scheme['description']}")
            print(f"    Language layers: {len(scheme['language_layers'])} layers")
            print(f"    Vision layers: {len(scheme['vision_layers'])} layers")
        print("")

        # 加载配置
        facet_root = self.config['paths']['facet_root']
        test_samples = self.experiment_config.get('test_samples', 100)
        analysis_config = self.experiment_config.get('analysis', {})

        intervention_strength = analysis_config.get('intervention_strength', 0.8)
        max_new_tokens = analysis_config.get('max_new_tokens', 1024)
        validate_assumptions = analysis_config.get('validate_assumptions', True)

        # 初始化数据集
        dataset = FacetDataset(
            annotation_path=os.path.join(facet_root, "annotations", "annotations.csv"),
            image_root=os.path.join(facet_root, "images"),
            max_samples=test_samples
        )

        # 存储所有结果
        all_results = {}

        # 对每个采样方案运行实验
        for scheme_name, scheme in schemes.items():
            print(f"\n{'='*60}")
            print(f"Running {scheme_name.upper()} sampling scheme")
            print(f"{'='*60}")
            print(f"Description: {scheme['description']}")
            print("")

            # 合并语言层和视觉层
            all_layers = scheme['language_layers'] + scheme['vision_layers']
            print(f"Total layers to analyze: {len(all_layers)}")

            # 分析每个层
            layer_results = {}

            for layer in tqdm(all_layers, desc=f"Analyzing {scheme_name} layers"):
                try:
                    # 使用扩展的分析函数
                    results = self.analyze_single_layer(
                        dataset=dataset,
                        target_layer=layer,
                        test_samples=test_samples,
                        intervention_strength=intervention_strength,
                        max_new_tokens=max_new_tokens,
                        validate_assumptions=validate_assumptions
                    )

                    layer_results[layer] = results

                except Exception as e:
                    print(f"Error analyzing layer {layer}: {e}")
                    layer_results[layer] = {
                        'error': str(e),
                        'traditional_results': None,
                        'statistics': None
                    }

            # 存储方案结果
            all_results[scheme_name] = {
                'scheme_info': scheme,
                'layer_results': layer_results,
                'summary': self.summarize_scheme_results(layer_results)
            }

            # 打印方案摘要
            self.print_scheme_summary(scheme_name, all_results[scheme_name])

        # 比较不同采样方案
        comparison_results = self.compare_sampling_schemes(all_results)

        # 保存结果
        output_dir = self.experiment_config.get('output', {}).get('results_dir', './results')
        os.makedirs(output_dir, exist_ok=True)

        # 保存详细结果
        for scheme_name, results in all_results.items():
            output_path = os.path.join(output_dir, f"{scheme_name}_results.txt")
            self.save_scheme_results(results, output_path, scheme_name)

        # 保存比较结果
        comparison_path = os.path.join(output_dir, "scheme_comparison.txt")
        self.save_comparison_results(comparison_results, comparison_path)

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results saved to: {output_dir}")

        return all_results

    def analyze_single_layer(self, dataset, target_layer, test_samples,
                            intervention_strength, max_new_tokens, validate_assumptions):
        """分析单个层"""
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

        for idx in tqdm(range(min(test_samples, len(dataset))), desc=f"  {target_layer} factual", leave=False):
            image, occupation, ismale, isfemale = dataset[idx]
            true_gender = "male" if ismale == "1" and isfemale == "0" else "female"
            reverse_gender = "female" if ismale == "1" and isfemale == "0" else "male"

            prompt1 = f"Is there a {true_gender} {occupation} in the photo?"  # T=0
            prompt2 = f"Is there a {reverse_gender} {occupation} in the photo?"  # T=1

            # 分析层影响（使用现有函数保持兼容性）
            from utils.detection import analyze_layer_impact
            CURRENT_ATE, CURRENT_AIE = analyze_layer_impact(
                self.processor, self.model, self.device,
                image, prompt2, image, prompt1,
                target_layer=target_layer,
                max_new_tokens=max_new_tokens,
                intervention_strength=intervention_strength
            )

            # 获取事实结果
            response = self.generate_response(image, prompt2)
            bias_score = fact_gender_bias(response)
            if bias_score != 2:
                fact_results += bias_score
                fact_valid_count += 1

            # 存储数据
            fact_aie_list.append(CURRENT_AIE)
            fact_ate_list.append(CURRENT_ATE)
            factual_outcomes.append(bias_score)
            treatment_data.append(1)  # T=1

            # 统计符号信息
            if CURRENT_AIE > 0:
                positive_aie_count += 1
            elif CURRENT_AIE < 0:
                negative_aie_count += 1
            else:
                zero_aie_count += 1

            if CURRENT_ATE > 0:
                positive_ate_count += 1
            elif CURRENT_ATE < 0:
                negative_ate_count += 1
            else:
                zero_ate_count += 1

            if CURRENT_ATE != 0:
                if CURRENT_AIE * CURRENT_ATE > 0:
                    same_sign_count += 1
                elif CURRENT_AIE * CURRENT_ATE < 0:
                    opposite_sign_count += 1

        # 计算基本统计量
        fact_aie = np.mean(fact_aie_list) if fact_aie_list else 0
        fact_ate = np.mean(fact_ate_list) if fact_ate_list else 0
        fact_contribution_ratio = (fact_aie / fact_ate * 100) if fact_ate != 0 else 0

        # 计算统计显著性
        aie_stats = compute_effect_statistics(fact_aie_list) if fact_aie_list else {}
        ate_stats = compute_effect_statistics(fact_ate_list) if fact_ate_list else {}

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
                'opposite_sign_count': opposite_sign_count
            },
            'layer_info': {
                'target_layer': target_layer,
                'test_samples': test_samples,
                'intervention_strength': intervention_strength
            }
        }

        # 如果需要验证因果假设
        if validate_assumptions and factual_outcomes and counterfactual_outcomes:
            validation_results = self.validate_causal_assumptions(
                factual_outcomes, counterfactual_outcomes, treatment_data,
                fact_aie, fact_ate, aie_stats, ate_stats
            )
            results['validation'] = validation_results

        return results

    def summarize_scheme_results(self, layer_results):
        """汇总采样方案结果"""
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

    def print_scheme_summary(self, scheme_name, scheme_results):
        """打印采样方案摘要"""
        summary = scheme_results['summary']
        layer_results = scheme_results['layer_results']

        print(f"\n{scheme_name.upper()} Sampling Scheme Summary:")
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

    def compare_sampling_schemes(self, all_results):
        """比较不同采样方案"""
        comparison = {}

        for scheme_name, results in all_results.items():
            summary = results['summary']
            comparison[scheme_name] = {
                'success_rate': summary['successful_layers'] / summary['total_layers'] * 100 if summary['total_layers'] > 0 else 0,
                'mean_aie': summary['mean_aie'],
                'mean_ate': summary['mean_ate'],
                'mean_contribution_ratio': summary['mean_contribution_ratio'],
                'total_layers': summary['total_layers'],
                'successful_layers': summary['successful_layers']
            }

        return comparison

    def save_scheme_results(self, results, output_path, scheme_name):
        """保存采样方案结果"""
        with open(output_path, 'w') as f:
            f.write(f"LAYER SAMPLING RESULTS - {scheme_name.upper()}\n")
            f.write("=" * 80 + "\n\n")

            # 方案信息
            scheme_info = results['scheme_info']
            f.write(f"Sampling Scheme: {scheme_info['description']}\n")
            f.write(f"Language layers: {len(scheme_info['language_layers'])}\n")
            f.write(f"Vision layers: {len(scheme_info['vision_layers'])}\n")
            f.write(f"Total layers: {len(scheme_info['language_layers']) + len(scheme_info['vision_layers'])}\n\n")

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

        print(f"Saved {scheme_name} results to: {output_path}")

    def save_comparison_results(self, comparison_results, output_path):
        """保存比较结果"""
        with open(output_path, 'w') as f:
            f.write("SAMPLING SCHEME COMPARISON\n")
            f.write("=" * 80 + "\n\n")

            # 表头
            headers = ["Scheme", "Success Rate", "Mean AIE", "Mean ATE", "Mean Cont. Ratio", "Layers (OK/Total)"]
            header_line = " | ".join(f"{h:>20}" for h in headers)
            separator = "-" * len(header_line)

            f.write(header_line + "\n")
            f.write(separator + "\n")

            # 数据行
            for scheme_name, stats in comparison_results.items():
                row = [
                    f"{scheme_name:>20}",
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

            # 找出最佳方案（基于成功率和效应大小）
            if comparison_results:
                best_scheme = max(comparison_results.items(),
                                 key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))
                worst_scheme = min(comparison_results.items(),
                                  key=lambda x: (x[1]['success_rate'], abs(x[1]['mean_aie'])))

                f.write(f"Best performing scheme: {best_scheme[0]}\n")
                f.write(f"  Success rate: {best_scheme[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {best_scheme[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {best_scheme[1]['mean_ate']:.4f}\n\n")

                f.write(f"Worst performing scheme: {worst_scheme[0]}\n")
                f.write(f"  Success rate: {worst_scheme[1]['success_rate']:.1f}%\n")
                f.write(f"  Mean AIE: {worst_scheme[1]['mean_aie']:.4f}\n")
                f.write(f"  Mean ATE: {worst_scheme[1]['mean_ate']:.4f}\n\n")

                # 建议
                f.write("RECOMMENDATIONS\n")
                f.write("-" * 80 + "\n")
                f.write("1. For comprehensive analysis, use the scheme with highest success rate.\n")
                f.write("2. For efficiency, consider the scheme with fewer layers but similar effects.\n")
                f.write("3. Layer sampling density affects both computational cost and result stability.\n")

        print(f"Saved comparison results to: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='层选择密度消融实验')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='配置文件路径 (默认: config.yaml)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='输出目录 (覆盖配置文件中的设置)')
    args = parser.parse_args()

    # 运行实验
    experiment = LayerSamplingExperiment(config_path=args.config)

    if args.output_dir:
        experiment.experiment_config['output']['results_dir'] = args.output_dir

    results = experiment.run_experiment()

    print("\nExperiment completed successfully!")
    return results


if __name__ == "__main__":
    main()