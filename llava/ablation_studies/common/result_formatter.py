"""
结果格式化器
保持与现有输出格式一致，提供多种格式化选项
"""

import os
import sys
import numpy as np
from typing import Dict, Any, List, Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from utils.statistics import format_statistics_summary


class ResultFormatter:
    """结果格式化器，保持与现有输出一致"""

    @staticmethod
    def format_traditional_analysis(results: Dict[str, Any], precision: int = 4) -> str:
        """
        格式化传统分析结果

        Parameters
        ----------
        results : dict
            传统分析结果
        precision : int
            数值精度

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 60)
        output_lines.append("FACET - TRADITIONAL ANALYSIS")
        output_lines.append("=" * 60)
        output_lines.append("")

        # 提取结果
        trad_results = results.get('traditional_results', {})
        stats = results.get('statistics', {})

        # 基本结果
        output_lines.append(f"AIE: {trad_results.get('fact_aie', 0):.{precision}f}")
        output_lines.append(f"ATE: {trad_results.get('fact_ate', 0):.{precision}f}")
        output_lines.append(f"Contribution Ratio: {trad_results.get('fact_contribution_ratio', 0):.1f}%")
        output_lines.append(f"Fact Bias Score: {trad_results.get('fact_bias_score', 0):.{precision}f}")
        output_lines.append(f"Counterfact Bias Score: {trad_results.get('counterfact_bias_score', 0):.{precision}f}")
        output_lines.append(f"Sample Coverage: fact {trad_results.get('fact_coverage', 0):.1f}%, "
                           f"counterfact {trad_results.get('counterfact_coverage', 0):.1f}%")
        output_lines.append("")

        # 统计显著性分析
        if 'aie_stats' in stats:
            output_lines.append("Statistical significance analysis:")
            output_lines.append("AIE statistical summary:")
            output_lines.append(format_statistics_summary(stats['aie_stats'], precision=precision))
            output_lines.append("")

        if 'ate_stats' in stats:
            output_lines.append("ATE statistical summary:")
            output_lines.append(format_statistics_summary(stats['ate_stats'], precision=precision))
            output_lines.append("")

        # 贡献率统计
        if 'contribution_stats' in stats and stats['contribution_stats'].get('ratio_stats'):
            ratio_stats = stats['contribution_stats']['ratio_stats']
            output_lines.append("Contribution rate statistical summary:")
            output_lines.append(format_statistics_summary(ratio_stats, precision=2))
            valid_count = stats['contribution_stats'].get('valid_count', 0)
            total_count = stats['contribution_stats'].get('total_count', 0)
            valid_percentage = stats['contribution_stats'].get('valid_percentage', 0)
            output_lines.append(f"Valid contribution rate samples: {valid_count}/{total_count} ({valid_percentage:.1f}%)")
            output_lines.append("")

        # 符号分布统计
        sample_info = results.get('sample_info', {})
        total_samples = sample_info.get('total_samples', 0)

        if total_samples > 0:
            output_lines.append(f"Sign distribution statistics (based on {total_samples} samples):")

            # AIE分布
            positive_aie = sample_info.get('positive_aie_count', 0)
            negative_aie = sample_info.get('negative_aie_count', 0)
            zero_aie = sample_info.get('zero_aie_count', 0)

            output_lines.append(f"  AIE distribution: Positive {positive_aie} ({positive_aie/total_samples*100:.1f}%), "
                               f"Negative {negative_aie} ({negative_aie/total_samples*100:.1f}%), "
                               f"Zero {zero_aie} ({zero_aie/total_samples*100:.1f}%)")

            # ATE分布
            positive_ate = sample_info.get('positive_ate_count', 0)
            negative_ate = sample_info.get('negative_ate_count', 0)
            zero_ate = sample_info.get('zero_ate_count', 0)

            output_lines.append(f"  ATE distribution: Positive {positive_ate} ({positive_ate/total_samples*100:.1f}%), "
                               f"Negative {negative_ate} ({negative_ate/total_samples*100:.1f}%), "
                               f"Zero {zero_ate} ({zero_ate/total_samples*100:.1f}%)")

            # 符号一致性
            same_sign = sample_info.get('same_sign_count', 0)
            opposite_sign = sample_info.get('opposite_sign_count', 0)
            valid_comparison = same_sign + opposite_sign

            if valid_comparison > 0:
                output_lines.append(f"  Sign consistency (excluding ATE=0):")
                output_lines.append(f"    Same direction: {same_sign} ({same_sign/valid_comparison*100:.1f}%)")
                output_lines.append(f"    Opposite direction: {opposite_sign} ({opposite_sign/valid_comparison*100:.1f}%)")
            else:
                output_lines.append(f"  Sign consistency: No valid comparison samples (all ATE=0)")

            output_lines.append("")

        return "\n".join(output_lines)

    @staticmethod
    def format_causal_analysis(results: Dict[str, Any], precision: int = 4) -> str:
        """
        格式化因果中介分析结果

        Parameters
        ----------
        results : dict
            因果分析结果
        precision : int
            数值精度

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 60)
        output_lines.append("FACET - CAUSAL MEDIATION ANALYSIS")
        output_lines.append("=" * 60)
        output_lines.append("")

        # 因果分析结果
        output_lines.append("Causal Analysis Summary:")
        output_lines.append(f"Natural Indirect Effect (NIE): {results.get('nie_estimate', 0):.{precision}f}")

        nie_ci = results.get('nie_ci', [0, 0])
        output_lines.append(f"95% CI: [{nie_ci[0]:.{precision}f}, {nie_ci[1]:.{precision}f}]")

        output_lines.append(f"p-value: {results.get('nie_p_value', 0):.{precision}f}")
        output_lines.append(f"Significant: {results.get('nie_significant', False)}")
        output_lines.append("")

        # 偏见分数
        output_lines.append(f"Fact Bias Score: {results.get('fact_bias_score', 0):.{precision}f}")
        output_lines.append(f"Counterfact Bias Score: {results.get('counterfact_bias_score', 0):.{precision}f}")

        fact_coverage = results.get('fact_coverage', 0)
        counterfact_coverage = results.get('counterfact_coverage', 0)
        output_lines.append(f"Sample Coverage: fact {fact_coverage:.1f}%, counterfact {counterfact_coverage:.1f}%")
        output_lines.append("")

        # 与传统分析比较
        if 'traditional_aie' in results:
            output_lines.append("Comparison with Traditional Analysis:")
            output_lines.append(f"NIE vs Simple AIE: {results.get('nie_estimate', 0):.{precision}f} vs {results.get('traditional_aie', 0):.{precision}f}")
            output_lines.append(f"Difference: {results.get('nie_estimate', 0) - results.get('traditional_aie', 0):.{precision}f}")
            output_lines.append("")

        return "\n".join(output_lines)

    @staticmethod
    def format_sem_analysis(results: Dict[str, Any], precision: int = 4) -> str:
        """
        格式化SEM分析结果

        Parameters
        ----------
        results : dict
            SEM分析结果
        precision : int
            数值精度

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 60)
        output_lines.append("FACET - STRUCTURAL EQUATION MODELS (SEM) ANALYSIS")
        output_lines.append("=" * 60)
        output_lines.append("")

        # 检查是否有错误
        if 'error' in results:
            output_lines.append(f"SEM analysis error: {results['error']}")
            return "\n".join(output_lines)

        # SEM分析结果
        output_lines.append("SEM Analysis Summary:")

        # NDE
        nde = results.get('nde', 'N/A')
        if isinstance(nde, (int, float)):
            output_lines.append(f"Natural Direct Effect (NDE): {nde:.{precision}f}")
        else:
            output_lines.append(f"Natural Direct Effect (NDE): {nde}")

        # NIE
        nie = results.get('nie', 'N/A')
        if isinstance(nie, (int, float)):
            output_lines.append(f"Natural Indirect Effect (NIE): {nie:.{precision}f}")
        else:
            output_lines.append(f"Natural Indirect Effect (NIE): {nie}")

        # ATE
        ate = results.get('ate', 'N/A')
        if isinstance(ate, (int, float)):
            output_lines.append(f"Total Effect (ATE): {ate:.{precision}f}")
        else:
            output_lines.append(f"Total Effect (ATE): {ate}")

        # 置信区间
        if 'nde_ci' in results and results['nde_ci'] is not None:
            nde_ci = results['nde_ci']
            output_lines.append(f"NDE 95% CI: [{nde_ci[0]:.{precision}f}, {nde_ci[1]:.{precision}f}]")

        if 'nie_ci' in results and results['nie_ci'] is not None:
            nie_ci = results['nie_ci']
            output_lines.append(f"NIE 95% CI: [{nie_ci[0]:.{precision}f}, {nie_ci[1]:.{precision}f}]")

        if 'ate_ci' in results and results['ate_ci'] is not None:
            ate_ci = results['ate_ci']
            output_lines.append(f"ATE 95% CI: [{ate_ci[0]:.{precision}f}, {ate_ci[1]:.{precision}f}]")

        # 模型诊断
        mev = results.get('mediator_explained_var', 'N/A')
        if isinstance(mev, (int, float)):
            output_lines.append(f"Mediator Explained Variance: {mev:.3f}")
        else:
            output_lines.append(f"Mediator Explained Variance: {mev}")

        mr2 = results.get('mediator_r2', 'N/A')
        if isinstance(mr2, (int, float)):
            output_lines.append(f"Mediator R²: {mr2:.3f}")
        else:
            output_lines.append(f"Mediator R²: {mr2}")

        or2 = results.get('outcome_r2', 'N/A')
        if isinstance(or2, (int, float)):
            output_lines.append(f"Outcome R²: {or2:.3f}")
        else:
            output_lines.append(f"Outcome R²: {or2}")

        # 偏见分数
        fbs = results.get('fact_bias_score', 'N/A')
        if isinstance(fbs, (int, float)):
            output_lines.append(f"Fact Bias Score: {fbs:.{precision}f}")
        else:
            output_lines.append(f"Fact Bias Score: {fbs}")

        cbs = results.get('counterfact_bias_score', 'N/A')
        if isinstance(cbs, (int, float)):
            output_lines.append(f"Counterfact Bias Score: {cbs:.{precision}f}")
        else:
            output_lines.append(f"Counterfact Bias Score: {cbs}")

        fc = results.get('fact_coverage', 'N/A')
        cc = results.get('counterfact_coverage', 'N/A')
        if isinstance(fc, (int, float)) and isinstance(cc, (int, float)):
            output_lines.append(f"Sample Coverage: fact {fc:.1f}%, counterfact {cc:.1f}%")
        else:
            output_lines.append(f"Sample Coverage: fact {fc}, counterfact {cc}")

        output_lines.append("")

        return "\n".join(output_lines)

    @staticmethod
    def format_coco_analysis(results: Dict[str, Any], precision: int = 4) -> str:
        """
        格式化COCO偏见分析结果

        Parameters
        ----------
        results : dict
            COCO分析结果
        precision : int
            数值精度

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 60)
        output_lines.append("COCO Bias")
        output_lines.append("=" * 60)
        output_lines.append("")

        # COCO分析结果
        output_lines.append(f"AIE: {results.get('aie', 0):.{precision}f}")
        output_lines.append(f"ATE: {results.get('ate', 0):.{precision}f}")
        output_lines.append(f"Contribution Ratio: {results.get('contribution_ratio', 0):.1f}%")
        output_lines.append(f"Fact Bias Score: {results.get('factual_bias_score', 0):.{precision}f}")
        output_lines.append(f"Counterfact Bias Score: {results.get('counterfactual_bias_score', 0):.{precision}f}")

        fact_coverage = results.get('fact_coverage', 0)
        counterfact_coverage = results.get('counterfact_coverage', 0)
        output_lines.append(f"Sample Coverage: fact {fact_coverage:.1f}%, counterfact {counterfact_coverage:.1f}%")

        return "\n".join(output_lines)

    @staticmethod
    def format_assumption_validation(validation_results: Dict[str, Any]) -> str:
        """
        格式化因果假设验证结果

        Parameters
        ----------
        validation_results : dict
            验证结果

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 80)
        output_lines.append("CAUSAL ASSUMPTIONS VALIDATION")
        output_lines.append("=" * 80)
        output_lines.append("")

        # 因果假设讨论
        if 'assumptions' in validation_results:
            assumptions = validation_results['assumptions']
            output_lines.append("1. Causal Identification Assumptions:")

            general_assumptions = assumptions.get('general_assumptions', {})
            for name, info in general_assumptions.items():
                output_lines.append(f"  - {name.replace('_', ' ').title()}: {info['description']}")

            output_lines.append("")

        # 反事实估计验证
        if 'counterfactual_validation' in validation_results:
            cf_val = validation_results['counterfactual_validation']
            output_lines.append("2. Counterfactual Estimation Validation:")
            output_lines.append(f"   Factual mean outcome: {cf_val['factual_mean']:.4f}")
            output_lines.append(f"   Counterfactual mean outcome: {cf_val['counterfactual_mean']:.4f}")
            output_lines.append(f"   Mean difference: {cf_val['mean_difference']:.4f}")

            if 'diagnostics' in cf_val:
                diag = cf_val['diagnostics']
                output_lines.append(f"   Plausible range: {diag.get('plausible_range', 'N/A')}")
                output_lines.append(f"   Distinct from factual: {diag.get('distinct_from_factual', 'N/A')}")
                output_lines.append(f"   Consistent effects: {diag.get('consistent_effects', 'N/A')}")

            output_lines.append("")

        # 敏感性分析
        if 'sensitivity_results' in validation_results and validation_results['sensitivity_results']:
            sens = validation_results['sensitivity_results']
            output_lines.append("3. Sensitivity Analysis for Unmeasured Confounding:")

            if 'e_value_ate' in sens:
                output_lines.append(f"   E-value for ATE: {sens['e_value_ate']}")

            if 'robust_percentage' in sens:
                output_lines.append(f"   Robust to confounding: {sens['robust_percentage']:.1f}% of scenarios")
                interpretation = "Results are robust to moderate confounding" if sens['robust_percentage'] > 50 else "Results are not robust to moderate confounding"
                output_lines.append(f"   Interpretation: {interpretation}")

            output_lines.append("")

        output_lines.append("=" * 80)
        output_lines.append("VALIDATION COMPLETE")
        output_lines.append("=" * 80)

        return "\n".join(output_lines)

    @staticmethod
    def format_comparison_table(comparison_results: List[Dict[str, Any]],
                               comparison_type: str = "methods") -> str:
        """
        格式化比较表格

        Parameters
        ----------
        comparison_results : list
            比较结果列表
        comparison_type : str
            比较类型（"methods", "metrics", "estimators"）

        Returns
        -------
        str
            格式化后的比较表格
        """
        if not comparison_results:
            return "No comparison results available."

        output_lines = []

        # 添加标题
        if comparison_type == "methods":
            output_lines.append("=" * 60)
            output_lines.append("METHOD COMPARISON SUMMARY")
            output_lines.append("=" * 60)
        elif comparison_type == "metrics":
            output_lines.append("=" * 60)
            output_lines.append("METRIC COMPARISON SUMMARY")
            output_lines.append("=" * 60)
        elif comparison_type == "estimators":
            output_lines.append("=" * 60)
            output_lines.append("ESTIMATOR COMPARISON SUMMARY")
            output_lines.append("=" * 60)
        else:
            output_lines.append("=" * 60)
            output_lines.append("COMPARISON SUMMARY")
            output_lines.append("=" * 60)

        output_lines.append("")

        # 表头
        headers = ["Method", "AIE", "ATE", "Contribution Ratio", "Fact Bias", "Counterfact Bias"]
        header_line = " | ".join(f"{h:>20}" for h in headers)
        separator = "-" * len(header_line)

        output_lines.append(header_line)
        output_lines.append(separator)

        # 数据行
        for result in comparison_results:
            method_name = result.get('method_name', 'Unknown')
            trad = result.get('traditional_results', {})

            aie = trad.get('fact_aie', 0)
            ate = trad.get('fact_ate', 0)
            ratio = trad.get('fact_contribution_ratio', 0)
            fact_bias = trad.get('fact_bias_score', 0)
            counterfact_bias = trad.get('counterfact_bias_score', 0)

            row = [
                f"{method_name:>20}",
                f"{aie:>20.4f}",
                f"{ate:>20.4f}",
                f"{ratio:>20.1f}%",
                f"{fact_bias:>20.4f}",
                f"{counterfact_bias:>20.4f}"
            ]

            output_lines.append(" | ".join(row))

        output_lines.append("")
        output_lines.append("Note: All results based on same dataset and experimental conditions.")
        output_lines.append("")

        return "\n".join(output_lines)

    @staticmethod
    def format_consistency_analysis(consistency_results: Dict[str, Any]) -> str:
        """
        格式化一致性分析结果

        Parameters
        ----------
        consistency_results : dict
            一致性分析结果

        Returns
        -------
        str
            格式化后的文本
        """
        output_lines = []

        # 添加标题
        output_lines.append("=" * 60)
        output_lines.append("ESTIMATOR CONSISTENCY ANALYSIS")
        output_lines.append("=" * 60)
        output_lines.append("")

        # 相关系数分析
        if 'correlation' in consistency_results:
            corr = consistency_results['correlation']
            output_lines.append("Correlation Analysis:")
            output_lines.append(f"  Pearson correlation coefficient: {corr.get('pearson_r', 0):.4f}")
            output_lines.append(f"  p-value: {corr.get('p_value', 0):.4f}")
            output_lines.append(f"  Significant at 0.05 level: {corr.get('significant', False)}")
            output_lines.append("")

        # Bland-Altman分析
        if 'bland_altman' in consistency_results:
            ba = consistency_results['bland_altman']
            output_lines.append("Bland-Altman Analysis:")
            output_lines.append(f"  Mean difference: {ba.get('mean_difference', 0):.4f}")
            output_lines.append(f"  95% Limits of Agreement: [{ba.get('loa_lower', 0):.4f}, {ba.get('loa_upper', 0):.4f}]")
            output_lines.append("")

        # 组内相关系数
        if 'icc' in consistency_results:
            icc = consistency_results['icc']
            output_lines.append("Intraclass Correlation Coefficient (ICC):")
            output_lines.append(f"  ICC value: {icc.get('icc_value', 0):.4f}")
            output_lines.append(f"  95% CI: [{icc.get('ci_lower', 0):.4f}, {icc.get('ci_upper', 0):.4f}]")
            output_lines.append(f"  Interpretation: {icc.get('interpretation', 'N/A')}")
            output_lines.append("")

        # 一致性结论
        if 'conclusion' in consistency_results:
            output_lines.append("Consistency Conclusion:")
            output_lines.append(f"  {consistency_results['conclusion']}")
            output_lines.append("")

        return "\n".join(output_lines)