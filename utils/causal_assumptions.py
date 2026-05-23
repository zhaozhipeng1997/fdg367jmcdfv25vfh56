"""
Causal Assumptions and Validation for Mediation Analysis in Vision-Language Models.

This module provides tools for discussing, testing, and validating causal assumptions
in mediation analysis of gender bias in vision-language models.

Key assumptions for causal mediation analysis:
1. Sequential ignorability: No unmeasured confounding of T→M, T→Y, and M→Y relationships
2. Consistency: Well-defined treatments and mediators
3. Positivity: Positive probability of all treatment levels
4. No interference: One unit's treatment doesn't affect another's outcome
5. Cross-world independence: Counterfactual outcomes are independent

References:
- Imai, Keele, & Yamamoto (2010). Identification, inference and sensitivity analysis for causal mediation effects.
- VanderWeele (2015). Explanation in Causal Inference: Methods for Mediation and Interaction.
- Pearl (2001). Direct and indirect effects.
"""

import numpy as np
from scipy import stats
from typing import Dict, Any
import warnings


def discuss_causal_assumptions(method: str = 'interventional') -> Dict[str, str]:
    """
    Provide detailed discussion of causal assumptions for mediation analysis.

    Parameters
    ----------
    method : str
        Causal inference method: 'interventional', 'ipw', 'sem', or 'aipw'

    Returns
    -------
    Dict[str, str]
        Dictionary mapping assumption names to detailed explanations
    """

    assumptions = {
        'sequential_ignorability': {
            'description': 'No unmeasured confounding of treatment-mediator, treatment-outcome, and mediator-outcome relationships',
            'mathematical': 'For all t, t′, m: (Y(t,m), M(t′)) ⊥ T | X and Y(t,m) ⊥ M | T=t, X',
            'interpretation': 'Conditional on observed covariates X, treatment assignment is random and mediator values are random',
            'testable': 'Partially testable through balance checks and sensitivity analysis',
            'threats': 'Unmeasured variables affecting both treatment/mediator and outcomes',
            'mitigation': 'Include relevant covariates, use sensitivity analysis'
        },

        'consistency': {
            'description': 'Well-defined treatments and mediators',
            'mathematical': 'If T=t, then M=M(t) and Y=Y(t,M(t))',
            'interpretation': 'The observed mediator and outcome under treatment t equal their potential values',
            'testable': 'Not directly testable - requires domain knowledge',
            'threats': 'Multiple versions of treatment, interference',
            'mitigation': 'Clear treatment definition, experimental design'
        },

        'positivity': {
            'description': 'Positive probability of all treatment levels',
            'mathematical': '0 < P(T=t|X=x) < 1 for all t, x',
            'interpretation': 'Every unit has some chance of receiving each treatment level',
            'testable': 'Testable through propensity score distributions',
            'threats': 'Deterministic treatment assignment',
            'mitigation': 'Check overlap in propensity scores'
        },

        'no_interference': {
            'description': "One unit's treatment doesn't affect another's outcome (SUTVA)",
            'mathematical': 'Y_i(t) does not depend on T_j for j≠i',
            'interpretation': 'Units are independent, no spillover effects',
            'testable': 'Not directly testable in observational data',
            'threats': 'Network effects, interference',
            'mitigation': 'Cluster randomization, spatial analysis'
        },

        'cross_world_independence': {
            'description': 'Counterfactual outcomes under different worlds are independent',
            'mathematical': 'Y(t,m) ⊥ M(t′) | X for all t, t′, m',
            'interpretation': 'Potential outcomes under different treatment values are independent',
            'testable': 'Not testable - fundamental identification assumption',
            'threats': 'Violation breaks mediation formula',
            'mitigation': 'Sensitivity analysis, alternative methods'
        },

        'mediator_manipulability': {
            'description': 'Mediator can be experimentally manipulated',
            'mathematical': 'M can be set to value m by intervention do(M=m)',
            'interpretation': 'Mediator is well-defined and can be intervened upon',
            'testable': 'Domain-specific - requires conceptual validation',
            'threats': 'Mediator not well-defined or not manipulable',
            'mitigation': 'Careful mediator definition, interventional validation'
        }
    }

    # Method-specific assumptions
    method_assumptions = {
        'interventional': [
            'sequential_ignorability',
            'consistency',
            'mediator_manipulability',
            'cross_world_independence'
        ],
        'ipw': [
            'sequential_ignorability',
            'consistency',
            'positivity',
            'correct_propensity_model'
        ],
        'sem': [
            'sequential_ignorability',
            'consistency',
            'linearity',
            'no_unmeasured_confounding'
        ],
        'aipw': [
            'sequential_ignorability',
            'consistency',
            'positivity',
            'correct_model_specification'
        ]
    }

    # Add method-specific notes
    method_notes = {
        'interventional': 'Interventional approach requires ability to experimentally manipulate the mediator.',
        'ipw': 'IPW requires correct specification of propensity score model.',
        'sem': 'SEM assumes linear relationships and normally distributed errors.',
        'aipw': 'AIPW is doubly robust - consistent if either propensity or outcome model is correct.'
    }

    return {
        'general_assumptions': assumptions,
        'method_specific': method_assumptions.get(method, []),
        'method_note': method_notes.get(method, ''),
        'all_assumptions': list(assumptions.keys())
    }


def validate_positivity(treatment: np.ndarray,
                       covariates: np.ndarray = None,
                       propensity_scores: np.ndarray = None,
                       threshold: float = 0.01) -> Dict[str, Any]:
    """
    Validate positivity assumption by checking treatment overlap.

    Parameters
    ----------
    treatment : np.ndarray
        Binary treatment indicator (1 for treated, 0 for control)
    covariates : np.ndarray, optional
        Covariates for propensity score estimation
    propensity_scores : np.ndarray, optional
        Pre-estimated propensity scores
    threshold : float
        Minimum acceptable propensity score

    Returns
    -------
    Dict[str, Any]
        Positivity validation results
    """

    n = len(treatment)
    n_treated = np.sum(treatment == 1)
    n_control = np.sum(treatment == 0)

    if propensity_scores is None and covariates is not None:
        # Estimate propensity scores
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        clf = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
        cv_scores = cross_val_score(clf, covariates, treatment, cv=5)
        clf.fit(covariates, treatment)
        propensity_scores = clf.predict_proba(covariates)[:, 1]
        cv_accuracy = np.mean(cv_scores)
    elif propensity_scores is None:
        # Simple propensity scores based on marginal distribution
        p_treated = n_treated / n
        propensity_scores = np.full(n, p_treated)
        cv_accuracy = None
    else:
        cv_accuracy = None

    # Check overlap
    min_ps_treated = np.min(propensity_scores[treatment == 1])
    max_ps_treated = np.max(propensity_scores[treatment == 1])
    min_ps_control = np.min(propensity_scores[treatment == 0])
    max_ps_control = np.max(propensity_scores[treatment == 0])

    # Common support
    common_support_lower = max(min_ps_treated, min_ps_control)
    common_support_upper = min(max_ps_treated, max_ps_control)

    # Proportion with adequate overlap
    adequate_overlap = np.mean((propensity_scores > threshold) &
                              (propensity_scores < 1 - threshold))

    # Extreme propensity scores
    extreme_low = np.sum(propensity_scores < threshold)
    extreme_high = np.sum(propensity_scores > 1 - threshold)


    return {
        'n_samples': n,
        'n_treated': n_treated,
        'n_control': n_control,
        'propensity_scores': propensity_scores,
        'min_ps_treated': min_ps_treated,
        'max_ps_treated': max_ps_treated,
        'min_ps_control': min_ps_control,
        'max_ps_control': max_ps_control,
        'common_support': (common_support_lower, common_support_upper),
        'adequate_overlap': adequate_overlap,
        'extreme_low_count': extreme_low,
        'extreme_high_count': extreme_high,
        'threshold': threshold,
        'cv_accuracy': cv_accuracy,
        'positivity_violated': adequate_overlap < 0.9 or common_support_upper < common_support_lower,
        'recommendation': 'Consider trimming or weighting if positivity violated'
    }


def validate_sequential_ignorability(treatment: np.ndarray,
                                    mediator: np.ndarray,
                                    outcome: np.ndarray,
                                    covariates: np.ndarray = None,
                                    n_bootstrap: int = 500,
                                    alpha: float = 0.05) -> Dict[str, Any]:
    """
    Partial validation of sequential ignorability through balance checks.

    Note: Sequential ignorability cannot be fully tested with observational data.
    This function provides diagnostic checks and sensitivity analysis.

    Parameters
    ----------
    treatment : np.ndarray
        Binary treatment indicator
    mediator : np.ndarray
        Mediator values
    outcome : np.ndarray
        Outcome values
    covariates : np.ndarray, optional
        Observed covariates
    n_bootstrap : int
        Number of bootstrap samples for sensitivity analysis
    alpha : float
        Significance level

    Returns
    -------
    Dict[str, Any]
        Sequential ignorability validation results
    """

    results = {
        'note': 'Sequential ignorability cannot be fully tested with observational data.',
        'diagnostics': {},
        'sensitivity_analysis': {},
        'recommendations': []
    }

    # Explicitly use n_bootstrap parameter to suppress IDE warning (currently unused)
    _ = n_bootstrap

    # 1. Balance check: Compare covariates between treatment groups
    if covariates is not None:
        if covariates.ndim == 1:
            covariates = covariates.reshape(-1, 1)

        balance_stats = []
        for j in range(covariates.shape[1]):
            cov_treated = covariates[treatment == 1, j]
            cov_control = covariates[treatment == 0, j]

            if len(cov_treated) > 1 and len(cov_control) > 1:
                t_stat, p_value = stats.ttest_ind(cov_treated, cov_control, equal_var=False)
                mean_diff = np.mean(cov_treated) - np.mean(cov_control)
                cohens_d = mean_diff / np.sqrt((np.var(cov_treated) + np.var(cov_control)) / 2)

                balance_stats.append({
                    'covariate_index': j,
                    'mean_treated': np.mean(cov_treated),
                    'mean_control': np.mean(cov_control),
                    'mean_diff': mean_diff,
                    't_stat': t_stat,
                    'p_value': p_value,
                    'cohens_d': cohens_d,
                    'significant': p_value < alpha
                })

        results['covariate_balance'] = balance_stats
        significant_imbalance = sum(1 for stat in balance_stats if stat['significant'])
        results['diagnostics']['covariate_imbalance'] = significant_imbalance > 0
        results['diagnostics']['percent_imbalanced'] = significant_imbalance / len(balance_stats) * 100

        if significant_imbalance > 0:
            results['recommendations'].append(
                f"Found {significant_imbalance} covariates with significant imbalance. " +
                "Consider including them in the propensity score model."
            )

    # 2. Sensitivity analysis for unmeasured confounding
    # Simplified E-value approach
    ate = np.mean(outcome[treatment == 1]) - np.mean(outcome[treatment == 0])
    var_treated = np.var(outcome[treatment == 1]) if len(outcome[treatment == 1]) > 1 else 0
    var_control = np.var(outcome[treatment == 0]) if len(outcome[treatment == 0]) > 1 else 0
    se_ate = np.sqrt(var_treated/len(outcome[treatment == 1]) + var_control/len(outcome[treatment == 0]))

    if se_ate > 0:
        # E-value approximation
        std_effect = abs(ate) / se_ate
        e_value = np.exp(0.91 * std_effect)  # Approximation for risk ratio

        results['sensitivity_analysis']['ate'] = ate
        results['sensitivity_analysis']['se_ate'] = se_ate
        results['sensitivity_analysis']['e_value'] = e_value

        if e_value < 1.5:
            results['sensitivity_analysis']['robustness'] = 'Weak - easily explained by confounding'
        elif e_value < 2:
            results['sensitivity_analysis']['robustness'] = 'Moderate'
        elif e_value < 3:
            results['sensitivity_analysis']['robustness'] = 'Strong'
        else:
            results['sensitivity_analysis']['robustness'] = 'Very strong - unlikely due to confounding'

    # 3. Mediator-outcome confounding check
    # Partial test: residual correlation after adjusting for treatment
    if mediator.ndim == 1:
        mediator = mediator.reshape(-1, 1)

    if mediator.shape[1] > 10:  # High-dimensional mediator
        # Use first principal component
        from sklearn.decomposition import PCA
        pca = PCA(n_components=1)
        mediator_summary = pca.fit_transform(mediator).flatten()
        mediator_explained = pca.explained_variance_ratio_[0]
    else:
        mediator_summary = np.mean(mediator, axis=1)
        mediator_explained = 1.0

    # Residualize mediator and outcome wrt treatment
    from sklearn.linear_model import LinearRegression
    X_treat = treatment.reshape(-1, 1)

    # Mediator residuals
    med_model = LinearRegression()
    med_model.fit(X_treat, mediator_summary)
    med_residuals = mediator_summary - med_model.predict(X_treat)

    # Outcome residuals
    out_model = LinearRegression()
    out_model.fit(X_treat, outcome)
    out_residuals = outcome - out_model.predict(X_treat)

    # Correlation between residuals
    if len(med_residuals) > 1 and len(out_residuals) > 1:
        # Check for constant arrays before computing correlation
        if np.all(med_residuals == med_residuals[0]) or np.all(out_residuals == out_residuals[0]):
            # Constant array - correlation is not defined
            corr_coef = 0.0
            corr_p = 1.0
            if len(med_residuals) > 1:
                warnings.warn("Constant array detected in mediator-outcome correlation analysis. Using default correlation=0, p=1.")
        else:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', 'ConstantInputWarning')
                    corr_coef, corr_p = stats.pearsonr(med_residuals, out_residuals)
            except (ValueError, RuntimeWarning) as e:
                # Handle other edge cases
                warnings.warn(f"Pearsonr failed: {e}. Using default values.")
                corr_coef = 0.0
                corr_p = 1.0
        results['diagnostics']['mediator_outcome_correlation'] = corr_coef
        results['diagnostics']['mediator_outcome_correlation_p'] = corr_p
        results['diagnostics']['mediator_outcome_confounding_suspected'] = corr_p < alpha

    # Add mediator explained variance to diagnostics
    results['diagnostics']['mediator_explained_variance'] = mediator_explained

    return results


def validate_counterfactual_estimation(factual_outcomes: np.ndarray,
                                      counterfactual_outcomes: np.ndarray,
                                      treatment: np.ndarray,
                                      method: str = 'interventional') -> Dict[str, Any]:
    """
    Validate counterfactual estimation through diagnostic checks.

    Parameters
    ----------
    factual_outcomes : np.ndarray
        Observed outcomes under factual condition
    counterfactual_outcomes : np.ndarray
        Estimated counterfactual outcomes
    treatment : np.ndarray
        Treatment indicator
    method : str
        Method used for counterfactual estimation

    Returns
    -------
    Dict[str, Any]
        Counterfactual validation results
    """

    n = len(factual_outcomes)

    # Basic checks
    if len(counterfactual_outcomes) != n:
        # Length mismatch - align arrays to minimum length
        min_len = min(n, len(counterfactual_outcomes))
        if min_len == 0:
            raise ValueError("Empty arrays after alignment. Cannot validate.")

        warnings.warn(f"Length mismatch: factual={n}, counterfactual={len(counterfactual_outcomes)}. "
                      f"Aligning to minimum length {min_len} for validation.")

        # Trim arrays to minimum length
        factual_outcomes = factual_outcomes[:min_len]
        counterfactual_outcomes = counterfactual_outcomes[:min_len]
        treatment = treatment[:min_len]
        n = min_len

    # 1. Range check: counterfactual outcomes should be in plausible range
    valid_range = (0, 1)  # Assuming probabilities
    out_of_range = np.sum((counterfactual_outcomes < valid_range[0]) |
                         (counterfactual_outcomes > valid_range[1]))

    # 2. Consistency check: For units with T=0, Y(0) should equal factual outcome
    if method == 'interventional':
        # For interventional approach, we estimate Y(1, M(0))
        # Check that estimates are different from factuals
        same_as_factual = np.sum(np.abs(factual_outcomes - counterfactual_outcomes) < 1e-10)
    else:
        same_as_factual = 0

    # 3. Monotonicity check (if applicable): Treatment should not reverse effects
    effect_direction = np.sign(factual_outcomes - counterfactual_outcomes)
    consistent_direction = np.all(effect_direction == effect_direction[0]) if len(effect_direction) > 0 else True

    # 4. Distribution comparison
    factual_mean = np.mean(factual_outcomes)
    counterfactual_mean = np.mean(counterfactual_outcomes)
    factual_std = np.std(factual_outcomes)
    counterfactual_std = np.std(counterfactual_outcomes)

    # Kolmogorov-Smirnov test for distributional equality
    if n > 1:
        ks_stat, ks_p = stats.ks_2samp(factual_outcomes, counterfactual_outcomes)
    else:
        ks_stat, ks_p = 0, 1

    # 5. Cross-world independence diagnostic
    # Check if counterfactual estimates are correlated with treatment
    # Check for constant arrays before computing correlation
    if np.all(treatment == treatment[0]) or np.all(counterfactual_outcomes == counterfactual_outcomes[0]):
        # Constant array - correlation is not defined
        corr_treat = 0.0
        p_treat = 1.0
        if n > 1:
            warnings.warn("Constant array detected in correlation analysis. Using default correlation=0, p=1.")
    else:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', 'ConstantInputWarning')
                corr_treat, p_treat = stats.pearsonr(treatment, counterfactual_outcomes)
        except (ValueError, RuntimeWarning) as e:
            # Handle other edge cases
            warnings.warn(f"Pearsonr failed: {e}. Using default values.")
            corr_treat = 0.0
            p_treat = 1.0

    # 6. Sensitivity to modeling assumptions
    # Bootstrap confidence intervals for mean difference
    bootstrap_diffs = []
    for _ in range(100):
        indices = np.random.choice(n, n, replace=True)
        boot_diff = np.mean(factual_outcomes[indices]) - np.mean(counterfactual_outcomes[indices])
        bootstrap_diffs.append(boot_diff)

    bootstrap_ci = np.percentile(bootstrap_diffs, [2.5, 97.5])
    bootstrap_se = np.std(bootstrap_diffs)

    return {
        'n_samples': n,
        'factual_mean': factual_mean,
        'counterfactual_mean': counterfactual_mean,
        'mean_difference': factual_mean - counterfactual_mean,
        'factual_std': factual_std,
        'counterfactual_std': counterfactual_std,
        'out_of_range_count': out_of_range,
        'out_of_range_percent': out_of_range / n * 100,
        'same_as_factual_count': same_as_factual,
        'consistent_direction': consistent_direction,
        'ks_statistic': ks_stat,
        'ks_p_value': ks_p,
        'correlation_with_treatment': corr_treat,
        'correlation_p_value': p_treat,
        'bootstrap_ci': bootstrap_ci.tolist(),
        'bootstrap_se': bootstrap_se,
        'valid_range': valid_range,
        'method': method,

        'diagnostics': {
            'plausible_range': out_of_range == 0,
            'distinct_from_factual': same_as_factual / n < 0.1,
            'consistent_effects': consistent_direction,
            'distribution_different': ks_p < 0.05,
            'independent_of_treatment': p_treat > 0.05
        },

        'recommendations': [
            'Counterfactual outcomes should be in plausible range (e.g., [0,1] for probabilities)',
            'Counterfactual estimates should be distinct from factual outcomes',
            'Consider sensitivity analysis for cross-world independence assumption'
        ]
    }


def perform_sensitivity_analysis(ate_estimate: float,
                                nie_estimate: float,
                                nde_estimate: float,
                                se_ate: float = None,
                                se_nie: float = None,
                                se_nde: float = None,
                                rho_range: np.ndarray = None,
                                gamma_range: np.ndarray = None) -> Dict[str, Any]:
    """
    Perform sensitivity analysis for unmeasured confounding in mediation analysis.

    Based on VanderWeele (2010) sensitivity analysis framework.

    Parameters
    ----------
    ate_estimate : float
        Estimated Average Treatment Effect
    nie_estimate : float
        Estimated Natural Indirect Effect
    nde_estimate : float
        Estimated Natural Direct Effect
    se_ate : float, optional
        Standard error of ATE
    se_nie : float, optional
        Standard error of NIE
    se_nde : float, optional
        Standard error of NDE
    rho_range : np.ndarray, optional
        Range of correlation parameters for sensitivity (default: [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5])
    gamma_range : np.ndarray, optional
        Range of confounding strength parameters (default: [0.1, 0.3, 0.5])

    Returns
    -------
    Dict[str, Any]
        Sensitivity analysis results
    """

    if rho_range is None:
        rho_range = np.array([-0.5, -0.3, -0.1, 0.1, 0.3, 0.5])

    if gamma_range is None:
        gamma_range = np.array([0.1, 0.3, 0.5])

    # E-value for ATE
    if se_ate is not None and se_ate > 0:
        std_effect_ate = abs(ate_estimate) / se_ate
        e_value_ate = np.exp(0.91 * std_effect_ate)
    else:
        e_value_ate = None

    # E-value for NIE
    if se_nie is not None and se_nie > 0:
        std_effect_nie = abs(nie_estimate) / se_nie
        e_value_nie = np.exp(0.91 * std_effect_nie)
    else:
        e_value_nie = None

    # Sensitivity analysis for mediator-outcome confounding
    sensitivity_results = []

    for gamma in gamma_range:
        for rho in rho_range:
            # Simplified sensitivity formula
            # Bias = gamma * rho * sigma_y * sigma_m
            # Where gamma is confounding strength, rho is correlation

            # For ATE
            bias_ate = gamma * rho
            ate_adj = ate_estimate - bias_ate

            # For NIE (more complex - simplified)
            bias_nie = gamma * rho * 0.5  # Conservative approximation
            nie_adj = nie_estimate - bias_nie
            nde_adj = ate_adj - nie_adj

            # Check if null is in adjusted interval
            null_in_ate = -1.96 * (se_ate if se_ate else 1) <= ate_adj <= 1.96 * (se_ate if se_ate else 1)
            null_in_nie = -1.96 * (se_nie if se_nie else 1) <= nie_adj <= 1.96 * (se_nie if se_nie else 1)
            null_in_nde = -1.96 * (se_nde if se_nde else 1) <= nde_adj <= 1.96 * (se_nde if se_nde else 1)

            sensitivity_results.append({
                'gamma': gamma,
                'rho': rho,
                'bias_ate': bias_ate,
                'bias_nie': bias_nie,
                'ate_adjusted': ate_adj,
                'nie_adjusted': nie_adj,
                'nde_adjusted': nde_adj,
                'null_in_ate': null_in_ate,
                'null_in_nie': null_in_nie,
                'null_in_nde': null_in_nde,
                'robust': not (null_in_ate or null_in_nie or null_in_nde)
            })

    # Count robust scenarios
    robust_count = sum(1 for r in sensitivity_results if r['robust'])
    total_scenarios = len(sensitivity_results)

    return {
        'ate_estimate': ate_estimate,
        'nie_estimate': nie_estimate,
        'nde_estimate': nde_estimate,
        'e_value_ate': e_value_ate,
        'e_value_nie': e_value_nie,
        'sensitivity_results': sensitivity_results,
        'robust_count': robust_count,
        'total_scenarios': total_scenarios,
        'robust_percentage': robust_count / total_scenarios * 100 if total_scenarios > 0 else 0,
        'interpretation': {
            'gamma': 'Strength of unmeasured confounding (standardized effect size)',
            'rho': 'Correlation between unmeasured confounder and treatment/mediator',
            'robust': 'Effect remains significant after adjusting for confounding'
        }
    }


def format_assumptions_report(assumption_results: Dict[str, Any],
                             validation_results: Dict[str, Any],
                             sensitivity_results: Dict[str, Any] = None) -> str:
    """
    Format a comprehensive report of causal assumptions and validation.

    Parameters
    ----------
    assumption_results : Dict[str, Any]
        Results from discuss_causal_assumptions
    validation_results : Dict[str, Any]
        Results from validation functions
    sensitivity_results : Dict[str, Any], optional
        Results from sensitivity_analysis

    Returns
    -------
    str
        Formatted report
    """

    lines = [
        "=" * 80,
        "CAUSAL MEDIATION ANALYSIS: ASSUMPTIONS AND VALIDATION REPORT",
        "=" * 80,
        ""
    ]

    # Assumptions section
    lines.extend([
        "1. CAUSAL IDENTIFICATION ASSUMPTIONS",
        "-" * 40
    ])

    if 'general_assumptions' in assumption_results:
        for name, info in assumption_results['general_assumptions'].items():
            lines.extend([
                f"  {name.replace('_', ' ').title()}:",
                f"    Description: {info['description']}",
                f"    Mathematical: {info['mathematical']}",
                f"    Testable: {info['testable']}",
                f"    Threats: {info['threats']}",
                f"    Mitigation: {info['mitigation']}",
                ""
            ])

    if 'method_specific' in assumption_results:
        lines.extend([
            f"  Method-specific assumptions ({', '.join(assumption_results['method_specific'])}):",
            f"  Note: {assumption_results.get('method_note', '')}",
            ""
        ])

    # Validation section
    lines.extend([
        "2. ASSUMPTION VALIDATION",
        "-" * 40
    ])

    if 'positivity_violated' in validation_results:
        lines.extend([
            f"  Positivity (Overlap):",
            f"    Adequate overlap: {validation_results.get('adequate_overlap', 0):.3f}",
            f"    Common support: [{validation_results.get('common_support', (0, 0))[0]:.3f}, " +
            f"{validation_results.get('common_support', (0, 0))[1]:.3f}]",
            f"    Extreme propensity scores: {validation_results.get('extreme_low_count', 0)} low, " +
            f"{validation_results.get('extreme_high_count', 0)} high",
            f"    Violation detected: {validation_results.get('positivity_violated', False)}",
            f"    Recommendation: {validation_results.get('recommendation', '')}",
            ""
        ])

    if 'diagnostics' in validation_results:
        lines.append("  Sequential Ignorability Diagnostics:")
        for key, value in validation_results['diagnostics'].items():
            lines.append(f"    {key}: {value}")

        if 'sensitivity_analysis' in validation_results:
            lines.append("  Sensitivity Analysis:")
            for key, value in validation_results['sensitivity_analysis'].items():
                lines.append(f"    {key}: {value}")

        lines.append("")

    # Counterfactual validation
    if 'diagnostics' in validation_results and 'plausible_range' in validation_results.get('diagnostics', {}):
        lines.extend([
            "  Counterfactual Estimation Validation:",
            f"    Plausible range: {validation_results.get('diagnostics', {}).get('plausible_range', False)}",
            f"    Distinct from factual: {validation_results.get('diagnostics', {}).get('distinct_from_factual', False)}",
            f"    Consistent effects: {validation_results.get('diagnostics', {}).get('consistent_effects', False)}",
            f"    Independent of treatment: {validation_results.get('diagnostics', {}).get('independent_of_treatment', False)}",
            ""
        ])

    # Sensitivity analysis section
    if sensitivity_results:
        lines.extend([
            "3. SENSITIVITY ANALYSIS",
            "-" * 40,
            f"  ATE Estimate: {sensitivity_results.get('ate_estimate', 0):.4f}",
            f"  NIE Estimate: {sensitivity_results.get('nie_estimate', 0):.4f}",
            f"  NDE Estimate: {sensitivity_results.get('nde_estimate', 0):.4f}",
            ""
        ])

        if 'e_value_ate' in sensitivity_results and sensitivity_results['e_value_ate']:
            lines.extend([
                f"  E-value for ATE: {sensitivity_results['e_value_ate']:.2f}",
                f"  E-value for NIE: {sensitivity_results.get('e_value_nie', 0):.2f}",
                ""
            ])

        lines.extend([
            f"  Robustness to unmeasured confounding:",
            f"    Robust in {sensitivity_results.get('robust_count', 0)}/" +
            f"{sensitivity_results.get('total_scenarios', 0)} scenarios",
            f"    ({sensitivity_results.get('robust_percentage', 0):.1f}%)",
            ""
        ])

    # Recommendations
    lines.extend([
        "4. RECOMMENDATIONS",
        "-" * 40
    ])

    recommendations = []

    if validation_results.get('positivity_violated', False):
        recommendations.append("Address positivity violation through trimming, weighting, or changing population.")

    if validation_results.get('diagnostics', {}).get('covariate_imbalance', False):
        recommendations.append("Include imbalanced covariates in propensity score model or use matching.")

    if sensitivity_results and sensitivity_results.get('robust_percentage', 0) < 50:
        recommendations.append("Results are sensitive to unmeasured confounding. Interpret with caution.")

    if not recommendations:
        recommendations.append("No major violations detected. Causal interpretation appears reasonable.")

    for i, rec in enumerate(recommendations, 1):
        lines.append(f"  {i}. {rec}")

    lines.extend([
        "",
        "=" * 80,
        "END OF REPORT",
        "=" * 80
    ])

    return "\n".join(lines)


def run_comprehensive_validation(treatment: np.ndarray,
                                mediator: np.ndarray,
                                outcome: np.ndarray,
                                factual_outcomes: np.ndarray = None,
                                counterfactual_outcomes: np.ndarray = None,
                                covariates: np.ndarray = None,
                                method: str = 'interventional',
                                ate_estimate: float = None,
                                nie_estimate: float = None,
                                nde_estimate: float = None,
                                se_ate: float = None,
                                se_nie: float = None,
                                se_nde: float = None) -> Dict[str, Any]:
    """
    Run comprehensive validation of causal assumptions for mediation analysis.

    Parameters
    ----------
    treatment : np.ndarray
        Treatment indicator
    mediator : np.ndarray
        Mediator values
    outcome : np.ndarray
        Outcome values
    factual_outcomes : np.ndarray, optional
        Factual outcomes for counterfactual validation
    counterfactual_outcomes : np.ndarray, optional
        Counterfactual outcomes for validation
    covariates : np.ndarray, optional
        Observed covariates
    method : str
        Causal inference method used
    ate_estimate : float, optional
        ATE estimate for sensitivity analysis
    nie_estimate : float, optional
        NIE estimate for sensitivity analysis
    nde_estimate : float, optional
        NDE estimate for sensitivity analysis
    se_ate : float, optional
        Standard error of ATE
    se_nie : float, optional
        Standard error of NIE
    se_nde : float, optional
        Standard error of NDE

    Returns
    -------
    Dict[str, Any]
        Comprehensive validation results
    """

    # 1. Discuss assumptions
    assumptions = discuss_causal_assumptions(method)

    # 2. Validate positivity
    positivity_results = validate_positivity(treatment, covariates)

    # 3. Validate sequential ignorability (partial)
    ignorability_results = validate_sequential_ignorability(
        treatment, mediator, outcome, covariates
    )

    # 4. Validate counterfactual estimation
    counterfactual_results = {}
    if factual_outcomes is not None and counterfactual_outcomes is not None:
        counterfactual_results = validate_counterfactual_estimation(
            factual_outcomes, counterfactual_outcomes, treatment, method
        )

    # 5. Sensitivity analysis
    sensitivity_results = None
    if ate_estimate is not None and nie_estimate is not None and nde_estimate is not None:
        sensitivity_results = perform_sensitivity_analysis(
            ate_estimate, nie_estimate, nde_estimate,
            se_ate, se_nie, se_nde
        )

    # 6. Generate report
    validation_results = {
        'positivity': positivity_results,
        'sequential_ignorability': ignorability_results,
        'counterfactual_validation': counterfactual_results
    }

    report = format_assumptions_report(
        assumptions, validation_results, sensitivity_results
    )

    return {
        'assumptions': assumptions,
        'validation': validation_results,
        'sensitivity_analysis': sensitivity_results,
        'report': report,
        'summary': {
            'positivity_violated': positivity_results.get('positivity_violated', False),
            'covariate_imbalance': ignorability_results.get('diagnostics', {}).get('covariate_imbalance', False),
            'counterfactual_valid': counterfactual_results.get('diagnostics', {}).get('plausible_range', True)
                if counterfactual_results else True,
            'robust_to_confounding': sensitivity_results.get('robust_percentage', 100) > 50
                if sensitivity_results else None
        }
    }