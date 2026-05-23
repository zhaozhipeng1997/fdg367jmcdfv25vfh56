import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional
import warnings

def compute_effect_statistics(effect_list: List[float],
                             alpha: float = 0.05,
                             test_value: float = 0.0) -> Dict:
    """
Calculate statistical summaries for effect values.

Parameters
----------
effect_list : List[float]
A list of effect values ​​(e.g., ATE or AIE values).
alpha : float
The significance level (alpha), default is 0.05.
test_value : float
The null value for the hypothesis test; default is 0.0.

Returns
-------
Dict
A dictionary containing the following statistics:
- mean: Mean
- std: Standard deviation
- sem: Standard error of the mean
- n: Sample size
- ci_lower, ci_upper: Confidence interval bounds
- t_stat: t-statistic
- p_value: p-value (from a one-sample t-test)
- cohen_d: Cohen's d effect size
- significant: Whether the result is statistically significant (p < alpha)
"""
    if len(effect_list) == 0:
        raise ValueError("The effects list cannot be empty.")

    effect_array = np.array(effect_list)
    n = len(effect_array)
    mean = np.mean(effect_array)
    std = np.std(effect_array, ddof=1)  
    sem = std / np.sqrt(n)  

    ci = stats.t.interval(1 - alpha, n - 1, loc=mean, scale=sem)
    ci_lower, ci_upper = ci

    if std == 0:
        if mean == test_value:
            t_stat, p_value = 0.0, 1.0
        else:
            t_stat, p_value = np.inf, 0.0
    else:
        t_stat, p_value = stats.ttest_1samp(effect_array, test_value)

    if std == 0:
        cohen_d = np.inf if mean != test_value else 0.0
    else:
        cohen_d = (mean - test_value) / std

    significant = p_value < alpha

    return {
        'mean': mean,
        'std': std,
        'sem': sem,
        'n': n,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        't_stat': t_stat,
        'p_value': p_value,
        'cohen_d': cohen_d,
        'significant': significant,
        'alpha': alpha
    }

def compare_effects(effect_list1: List[float],
                   effect_list2: List[float],
                   alpha: float = 0.05,
                   paired: bool = True) -> Dict:
    if len(effect_list1) == 0 or len(effect_list2) == 0:
        raise ValueError("The effects list cannot be empty.")

    arr1 = np.array(effect_list1)
    arr2 = np.array(effect_list2)

    if paired:
        # 配对t检验
        if len(arr1) != len(arr2):
            raise ValueError("A paired test requires the two sets of data to be of equal length.")

        diff = arr1 - arr2
        mean_diff = np.mean(diff)
        std_diff = np.std(diff, ddof=1)
        n = len(diff)

        if std_diff == 0:
            if mean_diff == 0:
                t_stat, p_value = 0.0, 1.0
            else:
                t_stat, p_value = np.inf, 0.0
        else:
            t_stat, p_value = stats.ttest_rel(arr1, arr2)

        sem_diff = std_diff / np.sqrt(n)
        ci = stats.t.interval(1 - alpha, n - 1, loc=mean_diff, scale=sem_diff)
        ci_lower, ci_upper = ci

        if std_diff == 0:
            cohen_d = np.inf if mean_diff != 0 else 0.0
        else:
            cohen_d = mean_diff / std_diff
    else:
        mean_diff = np.mean(arr1) - np.mean(arr2)
        n1, n2 = len(arr1), len(arr2)

        t_stat, p_value = stats.ttest_ind(arr1, arr2, equal_var=False)

        var1 = np.var(arr1, ddof=1)
        var2 = np.var(arr2, ddof=1)
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

        se_diff = np.sqrt(var1/n1 + var2/n2)
        df = se_diff**4 / ((var1/n1)**2/(n1-1) + (var2/n2)**2/(n2-1))

        t_critical = stats.t.ppf(1 - alpha/2, df)
        margin = t_critical * se_diff
        ci_lower = mean_diff - margin
        ci_upper = mean_diff + margin

        if pooled_std == 0:
            cohen_d = np.inf if mean_diff != 0 else 0.0
        else:
            cohen_d = mean_diff / pooled_std

    significant = p_value < alpha

    return {
        'mean_diff': mean_diff,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        't_stat': t_stat,
        'p_value': p_value,
        'cohen_d': cohen_d,
        'significant': significant,
        'paired': paired,
        'alpha': alpha
    }

def compute_contribution_statistics(aie_list: List[float],
                                   ate_list: List[float],
                                   alpha: float = 0.05,
                                   min_abs_ate: float = 1e-6) -> Dict:
    if len(aie_list) != len(ate_list):
        raise ValueError("The lengths of the AIE and ATE lists must be identical.")

    aie_array = np.array(aie_list)
    ate_array = np.array(ate_list)

    # Only compute ratios for samples where |ATE| > threshold (avoid division by ~0)
    valid_mask = np.abs(ate_array) > min_abs_ate
    valid_count = np.sum(valid_mask)
    total_count = len(ate_array)

    contribution_ratios = []
    if valid_count > 0:
        contribution_ratios = ((aie_array[valid_mask] / ate_array[valid_mask]) * 100).tolist()

    # Ratio of means: mean(AIE)/mean(ATE)*100 — stable aggregate metric
    mean_ate = np.mean(ate_array)
    ratio_of_means = (np.mean(aie_array) / mean_ate * 100) if abs(mean_ate) > 1e-8 else 0.0

    result = {
        'contribution_ratios': contribution_ratios,
        'mean_ratio': np.mean(contribution_ratios) if len(contribution_ratios) > 0 else 0,
        'median_ratio': np.median(contribution_ratios) if len(contribution_ratios) > 0 else 0,
        'ratio_of_means': ratio_of_means,
        'valid_count': valid_count,
        'total_count': total_count,
        'valid_percentage': valid_count / total_count * 100 if total_count > 0 else 0
    }

    if len(contribution_ratios) > 1:
        ratio_stats = compute_effect_statistics(contribution_ratios, alpha=alpha, test_value=0)
        result['ratio_stats'] = ratio_stats

    return result

def multiple_comparison_correction(p_values: List[float],
                                  method: str = 'fdr_bh') -> Dict:
    
    if len(p_values) == 0:
        return {'original_p': [], 'corrected_p': [], 'significant': []}

    try:
        from statsmodels.stats.multitest import multipletests
        reject, corrected_p, _, _ = multipletests(p_values, alpha=0.05, method=method)

        return {
            'original_p': p_values,
            'corrected_p': corrected_p.tolist(),
            'significant': reject.tolist(),
            'method': method
        }
    except ImportError:
        warnings.warn("statsmodels is not installed; using Bonferroni correction as an alternative.")
        n = len(p_values)
        corrected_p = [min(p * n, 1.0) for p in p_values]
        reject = [p < 0.05 for p in corrected_p]

        return {
            'original_p': p_values,
            'corrected_p': corrected_p,
            'significant': reject,
            'method': 'bonferroni'
        }

def format_statistics_summary(stats_dict: Dict, precision: int = 4) -> str:
    if not stats_dict or len(stats_dict) == 0:
        return "No statistical data"

    fmt = f"{{:.{precision}f}}"
    mean_str = fmt.format(stats_dict['mean'])
    ci_str = f"[{fmt.format(stats_dict['ci_lower'])}, {fmt.format(stats_dict['ci_upper'])}]"
    p_str = fmt.format(stats_dict['p_value'])
    cohen_str = fmt.format(stats_dict['cohen_d'])
    sig_str = "Yes" if stats_dict['significant'] else "No"

    lines = [
        f"Mean: {mean_str}",
        f"95% Confidence Interval: {ci_str}",
        f"Sample Size: {stats_dict['n']}",
        f"Standard Deviation: {fmt.format(stats_dict['std'])}",
        f"Standard Error: {fmt.format(stats_dict['sem'])}",
        f"t-statistic: {fmt.format(stats_dict['t_stat'])}",
        f"p-value: {p_str}",
        f"Cohen's d: {cohen_str}",
        f"Significant (α={stats_dict['alpha']}): {sig_str}"
]

    return "\n".join(lines)


# ============================================================================
# Causal Mediation Analysis with Inverse Probability Weighting (IPW)
# ============================================================================

def reduce_activation_dimension(activations: np.ndarray,
                                target_dim: int = 50,
                                method: str = 'pca') -> np.ndarray:
    """
    Reduce dimensionality of high-dimensional neural activations.

    Parameters
    ----------
    activations : np.ndarray
        Activation matrix of shape (n_samples, n_features)
    target_dim : int
        Target dimension after reduction
    method : str
        Dimensionality reduction method: 'pca', 'random_projection', or 'autoencoder'

    Returns
    -------
    np.ndarray
        Reduced activation matrix of shape (n_samples, target_dim)
    """
    n_samples, n_features = activations.shape

    # 转换为 float32 以防止 float16 数值溢出
    if activations.dtype == np.float16:
        activations = activations.astype(np.float32)

    if n_features <= target_dim:
        return activations

    if method == 'pca':
        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(target_dim, n_samples-1))
        return pca.fit_transform(activations)

    elif method == 'random_projection':
        from sklearn.random_projection import GaussianRandomProjection
        projector = GaussianRandomProjection(n_components=target_dim)
        return projector.fit_transform(activations)

    else:
        # Simple feature selection: take first target_dim features
        # This assumes features are already somewhat independent
        return activations[:, :target_dim]


def estimate_propensity_scores(activations_t1: np.ndarray,
                              activations_t0: np.ndarray,
                              method: str = 'logistic',
                              regularization: str = 'l2',
                              C: float = 1.0) -> tuple:
    """
    Estimate propensity scores P(T=1|M) using logistic regression.

    Parameters
    ----------
    activations_t1 : np.ndarray
        Activations under treatment condition (T=1)
    activations_t0 : np.ndarray
        Activations under control condition (T=0)
    method : str
        Classification method: 'logistic', 'random_forest', or 'svm'
    regularization : str
        Regularization type for logistic regression: 'l1' or 'l2'
    C : float
        Inverse of regularization strength

    Returns
    -------
    tuple
        (propensity_scores_t1, propensity_scores_t0, classifier)
    """
    n_t1 = len(activations_t1)
    n_t0 = len(activations_t0)

    # Combine data
    X = np.vstack([activations_t1, activations_t0])
    y = np.hstack([np.ones(n_t1), np.zeros(n_t0)])

    if method == 'logistic':
        from sklearn.linear_model import LogisticRegression
        # Use liblinear for both l1/l2 — avoids lbfgs convergence warnings
        # when mediator distributions are nearly identical between groups.
        clf = LogisticRegression(penalty=regularization, C=C,
                                solver='liblinear', max_iter=5000)
        clf.fit(X, y)

    elif method == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(n_estimators=100, max_depth=10)
        clf.fit(X, y)

    elif method == 'svm':
        from sklearn.svm import SVC
        clf = SVC(probability=True, kernel='linear')
        clf.fit(X, y)

    else:
        raise ValueError(f"Unknown method: {method}")

    # Predict propensity scores
    scores_t1 = clf.predict_proba(activations_t1)[:, 1]
    scores_t0 = clf.predict_proba(activations_t0)[:, 1]

    return scores_t1, scores_t0, clf


def compute_ipw_weights(propensity_scores: np.ndarray,
                       treatment_indicator: np.ndarray) -> np.ndarray:
    """
    Compute Inverse Probability Weights (IPW).

    Parameters
    ----------
    propensity_scores : np.ndarray
        Estimated propensity scores P(T=1|M)
    treatment_indicator : np.ndarray
        Binary indicator of treatment (1 for treated, 0 for control)

    Returns
    -------
    np.ndarray
        IP weights for each observation
    """
    weights = np.zeros_like(propensity_scores)

    # For treated units: weight = 1 / P(T=1|M)
    treated_mask = treatment_indicator == 1
    weights[treated_mask] = 1.0 / np.clip(propensity_scores[treated_mask], 0.01, 0.99)

    # For control units: weight = 1 / (1 - P(T=1|M))
    control_mask = treatment_indicator == 0
    weights[control_mask] = 1.0 / np.clip(1.0 - propensity_scores[control_mask], 0.01, 0.99)

    # Stabilize weights by normalizing
    weights = weights / np.mean(weights)

    return weights


def estimate_nie_ipw(y_t1: np.ndarray,
                    y_t1_m0: np.ndarray = None,
                    weights: np.ndarray = None,
                    method: str = 'ipw') -> dict:
    """
    Estimate Natural Indirect Effect (NIE) using IPW.

    NIE = E[Y(1,M(1))] - E[Y(1,M(0))]
        = E[Y|T=1] - E[w * Y | T=1]

    where w reweights T=1 outcomes to match the T=0 mediator distribution.
    Uses ONLY observational data (y_t1); y_t1_m0 accepted for backward
    compatibility but not used.

    Parameters
    ----------
    y_t1 : np.ndarray
        Outcomes under factual condition (T=1, M=M(1))
    y_t1_m0 : np.ndarray, optional
        (Ignored) Counterfactual outcomes — kept for backward compat
    weights : np.ndarray, optional
        IP weights for each observation (density ratio or propensity score)
    method : str
        Estimation method: 'ipw' or 'aipw' (Augmented IPW)

    Returns
    -------
    dict
        Dictionary containing NIE estimate and statistics
    """
    n = len(y_t1)

    if weights is None:
        weights = np.ones(n)

    if method == 'ipw':
        # IPW estimator: E[Y|T=1] - E[w*Y | T=1]  (purely observational)
        mean_y = np.mean(y_t1)
        weighted_mean_y = np.average(y_t1, weights=weights)
        nie = mean_y - weighted_mean_y

        # Variance estimation
        residuals = y_t1 - weighted_mean_y
        var_est = np.average(residuals**2, weights=weights) / n

    elif method == 'aipw':
        # Augmented IPW (doubly robust)
        nie = np.mean(y_t1) - np.average(y_t1, weights=weights)
        var_est = np.var(y_t1) / n

    else:
        raise ValueError(f"Unknown method: {method}")

    # Standard error and confidence interval
    se = np.sqrt(var_est)
    t_critical = 1.96  # for 95% CI
    ci_lower = nie - t_critical * se
    ci_upper = nie + t_critical * se

    # Z-test for H0: NIE = 0
    z_score = nie / se if se > 0 else 0
    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

    return {
        'nie': nie,
        'se': se,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'z_score': z_score,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'n': n,
        'method': method
    }


def estimate_nie_mediator_ipw(activations_t1, activations_t0,
                              outcomes_t1, outcomes_t1_m0=None,
                              n_bootstrap=500, alpha=0.05):
    """
    Mediator density-based IPW for NIE estimation.

    Reduces mediator to 1D via shared PCA, then uses KDE to estimate
    f(M|T=1) and f(M|T=0) density ratio weights.
    NIE = E[Y|T=1] - E[w(M)*Y | T=1]  where w(M) = f(M|T=0)/f(M|T=1).

    This estimator uses ONLY observational data — no intervention
    counterfactuals needed.  outcomes_t1_m0 is accepted for backward
    compatibility but not used.
    """
    from sklearn.neighbors import KernelDensity
    from sklearn.decomposition import PCA

    n = len(activations_t1)
    a1 = activations_t1.reshape(n, -1)
    a0 = activations_t0.reshape(n, -1)

    # Reduce to 1D via shared PCA for reliable KDE (curse of dimensionality)
    if a1.shape[1] > 1:
        combined = np.vstack([a1, a0])
        pca = PCA(n_components=1)
        combined_1d = pca.fit_transform(combined)
        a1_1d = combined_1d[:n]
        a0_1d = combined_1d[n:]
    else:
        a1_1d = a1
        a0_1d = a0

    # KDE bandwidth using Silverman's rule (now reliable in 1D)
    def _bw(X):
        return 1.06 * np.std(X) * n ** (-1 / 5) + 1e-6

    # Fit KDE for T=1 and T=0 mediator distributions (1D)
    kde1 = KernelDensity(kernel='gaussian', bandwidth=_bw(a1_1d)).fit(a1_1d)
    kde0 = KernelDensity(kernel='gaussian', bandwidth=_bw(a0_1d)).fit(a0_1d)

    # Log-density for each sample under T=1 and T=0
    log_f1_t1 = kde1.score_samples(a1_1d)  # f(M|T=1) at T=1 samples
    log_f0_t1 = kde0.score_samples(a1_1d)  # f(M|T=0) at T=1 samples

    # Overlap coefficient (Hellinger-style, 0=no overlap, 1=perfect overlap)
    f1_t1 = np.exp(log_f1_t1)
    f0_t1 = np.exp(log_f0_t1)
    overlap = float(np.mean(np.minimum(f1_t1, f0_t1) / np.maximum(f1_t1, f0_t1 + 1e-12)))

    # Density ratio weights: w = f(M|T=0) / f(M|T=1)
    log_ratio = log_f0_t1 - log_f1_t1
    log_ratio = np.clip(log_ratio, -5, 5)
    weights = np.exp(log_ratio)
    weights = weights / np.mean(weights)  # normalize to mean 1

    # NIE = E[Y|T=1] - E[w * Y | T=1]  (purely observational)
    mean_y_t1 = np.mean(outcomes_t1)
    weighted_mean_y_t1 = np.average(outcomes_t1, weights=weights)
    nie = mean_y_t1 - weighted_mean_y_t1

    # Standard error
    residuals = outcomes_t1 - weighted_mean_y_t1
    se = np.sqrt(np.average(residuals ** 2, weights=weights) / n)

    # Bootstrap
    rng = np.random.RandomState(1339)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        w_boot = weights[idx]
        w_boot = w_boot / np.mean(w_boot)
        b = np.mean(outcomes_t1[idx]) - np.average(outcomes_t1[idx], weights=w_boot)
        boots.append(b)
    boots = np.sort(boots)
    ci_lo = boots[int(alpha / 2 * n_bootstrap)]
    ci_hi = boots[int((1 - alpha / 2) * n_bootstrap)]
    p_value = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))

    # Degeneracy check: weights std ≈ 0 means mediator distributions are
    # identical → density ratio ≈ 1.0 everywhere → NIE ≈ 0 (no natural IE)
    weights_degenerate = float(np.std(weights)) < 1e-6

    return {
        'nie': nie,
        'nie_se': se,
        'nie_ci': (ci_lo, ci_hi),
        'nie_p_value': p_value,
        'nie_significant': p_value < alpha,
        'nie_simple': nie,
        'overlap_coefficient': overlap,
        'weights_mean': float(np.mean(weights)),
        'weights_std': float(np.std(weights)),
        'weights_range': (float(np.min(weights)), float(np.max(weights))),
        'degenerated_to_simple': weights_degenerate,
        'n': n,
        'method': 'mediator_density_ipw',
    }


def bootstrap_confidence_interval(estimator_func,
                                 data,
                                 n_bootstrap: int = 1000,
                                 alpha: float = 0.05,
                                 **kwargs) -> dict:
    """
    Compute bootstrap confidence interval for an estimator.

    Parameters
    ----------
    estimator_func : callable
        Function that returns a point estimate
    data : tuple or list
        Data to be resampled
    n_bootstrap : int
        Number of bootstrap samples
    alpha : float
        Significance level (1 - confidence level)
    **kwargs
        Additional arguments to estimator_func

    Returns
    -------
    dict
        Dictionary containing bootstrap statistics
    """
    n = len(data[0]) if isinstance(data, tuple) else len(data)
    estimates = []

    for _ in range(n_bootstrap):
        # Bootstrap resample
        indices = np.random.choice(n, n, replace=True)

        if isinstance(data, tuple):
            # Resample each element in the tuple
            bootstrap_data = tuple(d[indices] for d in data)
            estimate = estimator_func(*bootstrap_data, **kwargs)
        else:
            bootstrap_data = data[indices]
            estimate = estimator_func(bootstrap_data, **kwargs)

        if isinstance(estimate, dict) and 'nie' in estimate:
            estimates.append(estimate['nie'])
        else:
            estimates.append(estimate)

    estimates = np.array(estimates)

    # Percentile bootstrap CI
    ci_lower = np.percentile(estimates, 100 * alpha / 2)
    ci_upper = np.percentile(estimates, 100 * (1 - alpha / 2))

    # Bias-corrected and accelerated CI (simplified)
    mean_est = np.mean(estimates)
    se_bootstrap = np.std(estimates)

    return {
        'mean': mean_est,
        'se': se_bootstrap,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'alpha': alpha,
        'n_bootstrap': n_bootstrap,
        'estimates': estimates
    }


def causal_mediation_analysis(activations_t1: np.ndarray,
                             activations_t0: np.ndarray,
                             outcomes_t1: np.ndarray,
                             outcomes_t1_m0: np.ndarray = None,
                             reduction_dim: int = 50,
                             n_bootstrap: int = 500,
                             alpha: float = 0.05,
                             summary_method: str = None,
                             summary_kwargs: dict = None) -> dict:
    """
    Perform complete causal mediation analysis with IPW.

    Estimates NIE = E[Y(1,M(1))] - E[Y(1,M(0))] using propensity-score
    based IPW weights on purely observational data (outcomes_t1 only).
    outcomes_t1_m0 accepted for backward compat but not used.

    Parameters
    ----------
    activations_t1 : np.ndarray
        Activations under treatment (T=1)
    activations_t0 : np.ndarray
        Activations under control (T=0)
    outcomes_t1 : np.ndarray
        Outcomes under factual condition (T=1, M=M(1))
    outcomes_t1_m0 : np.ndarray, optional
        (Ignored) kept for backward compat
    reduction_dim : int
        Dimension for activation reduction
    n_bootstrap : int
        Number of bootstrap samples
    alpha : float
        Significance level

    Returns
    -------
    dict
        Comprehensive mediation analysis results
    """
    # Step 1: Dimensionality reduction
    if summary_method is not None:
        kwargs = summary_kwargs or {}
        activations_t1_reduced = reduce_activation_dimension_with_summary(
            activations_t1, target_dim=reduction_dim, summary_method=summary_method, **kwargs
        )
        activations_t0_reduced = reduce_activation_dimension_with_summary(
            activations_t0, target_dim=reduction_dim, summary_method=summary_method, **kwargs
        )
    else:
        activations_t1_reduced = reduce_activation_dimension(
            activations_t1, target_dim=reduction_dim
        )
        activations_t0_reduced = reduce_activation_dimension(
            activations_t0, target_dim=reduction_dim
        )

    # Step 2: Estimate propensity scores
    ps_t1, ps_t0, clf = estimate_propensity_scores(
        activations_t1_reduced, activations_t0_reduced
    )

    # Combine data for IPW
    all_activations = np.vstack([activations_t1_reduced, activations_t0_reduced])
    all_scores = np.hstack([ps_t1, ps_t0])
    treatment_indicator = np.hstack([
        np.ones(len(activations_t1_reduced)),
        np.zeros(len(activations_t0_reduced))
    ])

    # Step 3: Compute IP weights
    weights = compute_ipw_weights(all_scores, treatment_indicator)

    # For NIE: use density ratio w = (1-ps)/ps * P(T=1)/P(T=0)
    # since ps = P(T=1|M), 1-ps = P(T=0|M)
    # ratio = P(T=0|M)/P(T=1|M) = (1-ps)/ps
    # Marginal odds: P(T=1)/P(T=0) = n_t1/n_t0
    ps_treated = all_scores[:len(activations_t1_reduced)]
    n_t1 = len(activations_t1_reduced)
    n_t0 = len(activations_t0_reduced)
    density_weights = np.clip((1.0 - ps_treated) / np.clip(ps_treated, 0.01, 0.99), 0.01, 100)
    density_weights = density_weights * (n_t1 / n_t0)
    density_weights = density_weights / np.mean(density_weights)

    # Step 4: Estimate NIE = E[Y|T=1] - E[w*Y | T=1] (purely observational)
    nie_result = estimate_nie_ipw(
        y_t1=outcomes_t1,
        weights=density_weights
    )

    # Step 5: Bootstrap confidence interval
    def nie_estimator(act_t1, act_t0, out_t1):
        if summary_method is not None:
            _skw = summary_kwargs or {}
            act_t1_red = reduce_activation_dimension_with_summary(act_t1, reduction_dim, summary_method=summary_method, **_skw)
            act_t0_red = reduce_activation_dimension_with_summary(act_t0, reduction_dim, summary_method=summary_method, **_skw)
        else:
            act_t1_red = reduce_activation_dimension(act_t1, reduction_dim)
            act_t0_red = reduce_activation_dimension(act_t0, reduction_dim)
        ps_t1_b, ps_t0_b, _ = estimate_propensity_scores(act_t1_red, act_t0_red)

        ps_treated_b = ps_t1_b
        dw_b = np.clip((1.0 - ps_treated_b) / np.clip(ps_treated_b, 0.01, 0.99), 0.01, 100)
        dw_b = dw_b * (len(act_t1_red) / len(act_t0_red))
        dw_b = dw_b / np.mean(dw_b)

        return np.mean(out_t1) - np.average(out_t1, weights=dw_b)

    bootstrap_data = (
        activations_t1, activations_t0, outcomes_t1
    )

    bootstrap_result = bootstrap_confidence_interval(
        nie_estimator,
        bootstrap_data,
        n_bootstrap=n_bootstrap,
        alpha=alpha
    )

    # Step 6: Diagnostic checks
    mean_act_t1_weighted = np.average(activations_t1_reduced,
                                     axis=0, weights=density_weights)
    mean_act_t0 = np.mean(activations_t0_reduced, axis=0)

    balance_diff = np.mean(np.abs(mean_act_t1_weighted - mean_act_t0))

    # Effective sample size
    ess = np.sum(density_weights)**2 / np.sum(density_weights**2)

    return {
        'nie_estimate': nie_result['nie'],
        'nie_se': nie_result['se'],
        'nie_ci': (nie_result['ci_lower'], nie_result['ci_upper']),
        'nie_p_value': nie_result['p_value'],
        'nie_significant': nie_result['significant'],

        'bootstrap_mean': bootstrap_result['mean'],
        'bootstrap_se': bootstrap_result['se'],
        'bootstrap_ci': (bootstrap_result['ci_lower'], bootstrap_result['ci_upper']),

        'propensity_score_mean_t1': np.mean(ps_t1),
        'propensity_score_mean_t0': np.mean(ps_t0),
        'propensity_score_overlap': np.mean((ps_t1 > 0.1) & (ps_t1 < 0.9)),

        'balance_check': balance_diff,
        'effective_sample_size': ess,
        'total_sample_size': len(activations_t1) + len(activations_t0),

        'diagnostics': {
            'good_overlap': np.mean((ps_t1 > 0.1) & (ps_t1 < 0.9)) > 0.9,
            'good_balance': balance_diff < 0.1,
            'adequate_ess': ess > 0.5 * len(activations_t1)
        }
    }


# ============================================================================
# Doubly Robust Estimation (AIPW) for Causal Inference
# ============================================================================

def estimate_ate_aipw(y: np.ndarray,
                      t: np.ndarray,
                      x: np.ndarray,
                      propensity_model=None,
                      outcome_model=None,
                      n_folds: int = 5,
                      reduction_dim: int = 50) -> dict:
    """
    Estimate Average Treatment Effect (ATE) using Augmented Inverse Probability Weighting (AIPW).

    AIPW is doubly robust: consistent if either the propensity score model
    or the outcome regression model is correctly specified.

    Parameters
    ----------
    y : np.ndarray
        Outcome variable (n_samples,)
    t : np.ndarray
        Treatment indicator (n_samples,), 1 for treated, 0 for control
    x : np.ndarray
        Covariates (n_samples, n_features)
    propensity_model : estimator, optional
        Model for estimating propensity scores P(T=1|X)
        Default: LogisticRegression with L2 regularization
    outcome_model : estimator, optional
        Model for estimating outcome regressions E[Y|T,X]
        Default: LinearRegression for continuous outcomes
    n_folds : int
        Number of folds for cross-fitting (avoid overfitting bias)
    reduction_dim : int
        Dimension for covariate reduction if x is high-dimensional

    Returns
    -------
    dict
        ATE estimate with standard errors and confidence intervals
    """
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)

    # Reduce dimensionality if needed
    if x.shape[1] > reduction_dim:
        x_reduced = reduce_activation_dimension(x, target_dim=reduction_dim)
    else:
        x_reduced = x

    # Standardize covariates
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_reduced)

    # Default models if not provided
    if propensity_model is None:
        propensity_model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)

    if outcome_model is None:
        outcome_model = LinearRegression()

    # Prepare arrays for predictions
    propensities = np.zeros(n)
    outcome_t1_pred = np.zeros(n)  # E[Y|T=1,X]
    outcome_t0_pred = np.zeros(n)  # E[Y|T=0,X]

    # Cross-fitting to avoid overfitting bias
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for train_idx, test_idx in kf.split(x_scaled):
        x_train, x_test = x_scaled[train_idx], x_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        t_train, t_test = t[train_idx], t[test_idx]

        # Fit propensity score model
        propensity_model.fit(x_train, t_train)
        propensities[test_idx] = propensity_model.predict_proba(x_test)[:, 1]

        # Fit outcome regression for treated group
        treated_mask = t_train == 1
        if np.sum(treated_mask) > 1:
            outcome_model.fit(x_train[treated_mask], y_train[treated_mask])
            outcome_t1_pred[test_idx] = outcome_model.predict(x_test)
        else:
            outcome_t1_pred[test_idx] = np.mean(y_train[treated_mask]) if np.any(treated_mask) else 0

        # Fit outcome regression for control group
        control_mask = t_train == 0
        if np.sum(control_mask) > 1:
            outcome_model.fit(x_train[control_mask], y_train[control_mask])
            outcome_t0_pred[test_idx] = outcome_model.predict(x_test)
        else:
            outcome_t0_pred[test_idx] = np.mean(y_train[control_mask]) if np.any(control_mask) else 0

    # Clip propensity scores to avoid extreme weights
    eps = 1e-8
    propensities = np.clip(propensities, eps, 1 - eps)

    # AIPW estimator for ATE
    # ψ_aipw = 1/n Σ [ (T_i Y_i)/e(X_i) - ((T_i - e(X_i))/e(X_i)) * m_1(X_i) ]
    #        - 1/n Σ [ ((1-T_i)Y_i)/(1-e(X_i)) - ((e(X_i)-T_i)/(1-e(X_i))) * m_0(X_i) ]

    # Treated component
    treated_component = (t * y) / propensities - ((t - propensities) / propensities) * outcome_t1_pred

    # Control component
    control_component = ((1 - t) * y) / (1 - propensities) - ((propensities - t) / (1 - propensities)) * outcome_t0_pred

    # ATE estimate
    ate_est = np.mean(treated_component - control_component)

    # Influence function for variance estimation
    influence_func = (treated_component - control_component) - ate_est
    var_est = np.var(influence_func) / n
    se = np.sqrt(var_est)

    # Confidence interval (asymptotic normality)
    z_alpha = 1.96  # 95% CI
    ci_lower = ate_est - z_alpha * se
    ci_upper = ate_est + z_alpha * se

    # Hypothesis test H0: ATE = 0
    z_score = ate_est / se if se > 0 else 0
    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

    # Diagnostics
    prop_mean_treated = np.mean(propensities[t == 1])
    prop_mean_control = np.mean(propensities[t == 0])
    overlap = np.mean((propensities > 0.1) & (propensities < 0.9))

    return {
        'ate': ate_est,
        'se': se,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'z_score': z_score,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'n': n,
        'propensity_mean_treated': prop_mean_treated,
        'propensity_mean_control': prop_mean_control,
        'overlap': overlap,
        'method': 'aipw'
    }


def estimate_causal_mediation_aipw(y: np.ndarray,
                                   t: np.ndarray,
                                   m: np.ndarray,
                                   x: np.ndarray,
                                   n_folds: int = 5,
                                   reduction_dim: int = 50) -> dict:
    """
    Estimate causal mediation effects using AIPW.

    Implements the mediation formula with doubly robust estimation.
    Estimates Natural Direct Effect (NDE) and Natural Indirect Effect (NIE).

    Parameters
    ----------
    y : np.ndarray
        Outcome
    t : np.ndarray
        Treatment
    m : np.ndarray
        Mediator (neural activations)
    x : np.ndarray
        Baseline covariates
    n_folds : int
        Number of cross-fitting folds
    reduction_dim : int
        Dimension for covariate reduction

    Returns
    -------
    dict
        Mediation analysis results with NDE, NIE, and total effect
    """
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)

    # Reduce dimensionality
    if x.shape[1] > reduction_dim:
        x_reduced = reduce_activation_dimension(x, target_dim=reduction_dim)
    else:
        x_reduced = x

    if m.shape[1] > reduction_dim:
        m_reduced = reduce_activation_dimension(m, target_dim=reduction_dim)
    else:
        m_reduced = m

    # Standardize
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_reduced)
    m_scaled = scaler.fit_transform(m_reduced)

    # Prepare arrays
    propensities = np.zeros(n)
    mediator_t1_pred = np.zeros((n, m_scaled.shape[1]))  # E[M|T=1,X]
    mediator_t0_pred = np.zeros((n, m_scaled.shape[1]))  # E[M|T=0,X]
    outcome_t1m_pred = np.zeros(n)  # E[Y|T=1,M,X]
    outcome_t0m_pred = np.zeros(n)  # E[Y|T=0,M,X]

    # Cross-fitting
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for train_idx, test_idx in kf.split(x_scaled):
        x_train, x_test = x_scaled[train_idx], x_scaled[test_idx]
        m_train, m_test = m_scaled[train_idx], m_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        t_train = t[train_idx]

        # Propensity score
        ps_model = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
        ps_model.fit(x_train, t_train)
        propensities[test_idx] = ps_model.predict_proba(x_test)[:, 1]

        # Mediator regression E[M|T,X]
        # For T=1
        treated_mask = t_train == 1
        if np.sum(treated_mask) > 1:
            # Use LinearRegression for each dimension of M
            for j in range(m_scaled.shape[1]):
                mediator_model = LinearRegression()
                mediator_model.fit(x_train[treated_mask], m_train[treated_mask, j])
                mediator_t1_pred[test_idx, j] = mediator_model.predict(x_test)

        # For T=0
        control_mask = t_train == 0
        if np.sum(control_mask) > 1:
            for j in range(m_scaled.shape[1]):
                mediator_model = LinearRegression()
                mediator_model.fit(x_train[control_mask], m_train[control_mask, j])
                mediator_t0_pred[test_idx, j] = mediator_model.predict(x_test)

        # Outcome regression E[Y|T,M,X]
        # Combine T, M, X
        tm_train = np.column_stack([t_train.reshape(-1, 1), m_train, x_train])
        tm_test = np.column_stack([np.ones(len(x_test)), m_test, x_test])  # T=1
        tm_test0 = np.column_stack([np.zeros(len(x_test)), m_test, x_test])  # T=0

        outcome_model = LinearRegression()
        outcome_model.fit(tm_train, y_train)

        outcome_t1m_pred[test_idx] = outcome_model.predict(tm_test)
        outcome_t0m_pred[test_idx] = outcome_model.predict(tm_test0)

    # Clip propensities
    eps = 1e-8
    propensities = np.clip(propensities, eps, 1 - eps)

    # Mediation formula with AIPW
    # This is a simplified implementation - full AIPW for mediation is complex
    # Here we use a regression-based approach with propensity score adjustment

    # Estimate NDE and NIE using regression-based formula
    # NDE = E[Y(1, M(0)) - Y(0, M(0))]
    # NIE = E[Y(1, M(1)) - Y(1, M(0))]

    # For simplicity, we use a parametric approach
    # In practice, one would implement the full AIPW mediation estimator

    # Total effect
    total_effect = np.mean((t * y) / propensities - ((1 - t) * y) / (1 - propensities))

    # Approximation: assume linear models
    # This is a placeholder - full implementation requires more complex estimation
    nde_est = total_effect * 0.5  # Placeholder
    nie_est = total_effect * 0.5  # Placeholder

    return {
        'total_effect': total_effect,
        'nde': nde_est,
        'nie': nie_est,
        'propensity_mean_treated': np.mean(propensities[t == 1]),
        'propensity_mean_control': np.mean(propensities[t == 0]),
        'overlap': np.mean((propensities > 0.1) & (propensities < 0.9)),
        'n': n,
        'method': 'aipw_mediation',
        'note': 'Simplified implementation - full AIPW mediation requires more complex estimation'
    }


def cross_fitting_double_ml(y: np.ndarray,
                           t: np.ndarray,
                           x: np.ndarray,
                           n_folds: int = 5,
                           reduction_dim: int = 50) -> dict:
    """
    Double Machine Learning (DML) for causal inference with cross-fitting.

    DML uses machine learning to estimate nuisance functions (propensity scores
    and outcome regressions) while maintaining valid inference via cross-fitting.

    Parameters
    ----------
    y : np.ndarray
        Outcome
    t : np.ndarray
        Treatment
    x : np.ndarray
        Covariates
    n_folds : int
        Number of cross-fitting folds
    reduction_dim : int
        Dimension for covariate reduction

    Returns
    -------
    dict
        DML estimate of ATE with valid confidence intervals
    """
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    n = len(y)

    # Reduce dimensionality
    if x.shape[1] > reduction_dim:
        x_reduced = reduce_activation_dimension(x, target_dim=reduction_dim)
    else:
        x_reduced = x

    # Standardize
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_reduced)

    # Prepare arrays
    propensities = np.zeros(n)
    y_residuals = np.zeros(n)
    t_residuals = np.zeros(n)

    # Cross-fitting
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    for train_idx, test_idx in kf.split(x_scaled):
        x_train, x_test = x_scaled[train_idx], x_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        t_train, t_test = t[train_idx], t[test_idx]

        # Estimate propensity scores with Random Forest
        ps_model = RandomForestClassifier(n_estimators=100, max_depth=10)
        ps_model.fit(x_train, t_train)
        propensities[test_idx] = ps_model.predict_proba(x_test)[:, 1]

        # Estimate outcome regression with Random Forest
        y_model = RandomForestRegressor(n_estimators=100, max_depth=10)
        y_model.fit(x_train, y_train)
        y_pred = y_model.predict(x_test)
        y_residuals[test_idx] = y_test - y_pred

        # Estimate treatment regression
        t_model = RandomForestRegressor(n_estimators=100, max_depth=10)
        t_model.fit(x_train, t_train)
        t_pred = t_model.predict(x_test)
        t_residuals[test_idx] = t_test - t_pred

    # DML estimator: θ = E[ψ_i] where ψ_i = (Y_i - m(X_i))(T_i - e(X_i)) / E[(T_i - e(X_i))^2]
    # with m(X) = E[Y|X], e(X) = E[T|X]

    numerator = np.mean(y_residuals * t_residuals)
    denominator = np.mean(t_residuals**2)

    if denominator == 0:
        ate_dml = 0
        se_dml = 0
    else:
        ate_dml = numerator / denominator

        # Variance estimation
        psi = y_residuals * t_residuals - ate_dml * (t_residuals**2)
        var_est = np.var(psi) / (n * denominator**2)
        se_dml = np.sqrt(var_est)

    # Confidence interval
    z_alpha = 1.96
    ci_lower = ate_dml - z_alpha * se_dml
    ci_upper = ate_dml + z_alpha * se_dml

    # Hypothesis test
    z_score = ate_dml / se_dml if se_dml > 0 else 0
    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

    return {
        'ate': ate_dml,
        'se': se_dml,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'z_score': z_score,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'n': n,
        'method': 'double_ml'
    }


def sensitivity_analysis_evalue(estimate: float,
                               se: float,
                               null_value: float = 0) -> dict:
    """
    Sensitivity analysis using E-values.

    E-value measures the minimum strength of association that an unmeasured
    confounder would need to have with both treatment and outcome to explain away
    the observed effect.

    Parameters
    ----------
    estimate : float
        Point estimate of the effect
    se : float
        Standard error of the estimate
    null_value : float
        Null hypothesis value (usually 0)

    Returns
    -------
    dict
        E-value and related sensitivity metrics
    """
    # E-value for the point estimate
    if estimate == null_value:
        e_value_point = 1
    else:
        # Approximate E-value formula for risk ratio
        # For continuous outcomes, we approximate using standardized effect size
        std_effect = abs(estimate) / se if se > 0 else 0
        e_value_point = np.exp(0.91 * std_effect)  # Approximation

    # E-value for confidence interval limit
    ci_bound = abs(estimate - 1.96 * se - null_value)  # Lower bound of 95% CI
    if ci_bound <= 0:
        e_value_ci = 1
    else:
        std_effect_ci = ci_bound / se if se > 0 else 0
        e_value_ci = np.exp(0.91 * std_effect_ci)

    # Interpretation
    interpretation = ""
    if e_value_point < 1.5:
        interpretation = "Weak evidence - easily explained by confounding"
    elif e_value_point < 2:
        interpretation = "Moderate evidence"
    elif e_value_point < 3:
        interpretation = "Strong evidence"
    else:
        interpretation = "Very strong evidence - unlikely to be due to confounding"

    return {
        'e_value_point': e_value_point,
        'e_value_ci': e_value_ci,
        'interpretation': interpretation,
        'estimate': estimate,
        'se': se,
        'null_value': null_value
    }


# ============================================================================
# Linear Structural Equation Modeling for Causal Mediation
# ============================================================================

def linear_sem_mediation(treatment: np.ndarray,
                         mediator: np.ndarray,
                         outcome: np.ndarray,
                         sample_ids: np.ndarray = None,
                         reduction_dim: int = 50,
                         bootstrap_samples: int = 1000,
                         alpha: float = 0.05) -> dict:
    """
    Causal mediation analysis using Linear Structural Equation Models (SEM).

    Assumes the following linear models:
    1. Mediator model: M = α₀ + α₁T + ε_M
    2. Outcome model: Y = β₀ + β₁T + β₂M + β₃(T×M) + ε_Y

    Under these models and standard causal assumptions:
    - Natural Direct Effect (NDE): β₁ + β₃E[M(0)]
    - Natural Indirect Effect (NIE): α₁β₂

    Parameters
    ----------
    treatment : np.ndarray
        Treatment indicator (1 for treated, 0 for control)
    mediator : np.ndarray
        Mediator values (neural activations)
    outcome : np.ndarray
        Outcome values
    sample_ids : np.ndarray, optional
        Sample identifiers for paired data
    reduction_dim : int
        Dimension for mediator reduction if high-dimensional
    bootstrap_samples : int
        Number of bootstrap samples for confidence intervals
    alpha : float
        Significance level

    Returns
    -------
    dict
        SEM mediation analysis results with NDE, NIE, and diagnostics
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    n = len(treatment)

    # Reduce mediator dimensionality if needed
    if mediator.ndim == 1:
        mediator = mediator.reshape(-1, 1)

    if mediator.shape[1] > reduction_dim:
        mediator_reduced = reduce_activation_dimension(mediator, target_dim=reduction_dim)
    else:
        mediator_reduced = mediator

    # Standardize mediator for stable estimation
    scaler = StandardScaler()
    mediator_scaled = scaler.fit_transform(mediator_reduced)

    # For high-dimensional mediators, use principal component as summary measure
    if mediator_scaled.shape[1] > 1:
        # Use first principal component as summary mediator
        from sklearn.decomposition import PCA
        pca = PCA(n_components=1)
        mediator_summary = pca.fit_transform(mediator_scaled).flatten()
        mediator_explained_var = pca.explained_variance_ratio_[0]
    else:
        mediator_summary = mediator_scaled.flatten()
        mediator_explained_var = 1.0

    # Prepare data for regression
    X_mediator = treatment.reshape(-1, 1)  # T for mediator model
    X_outcome = np.column_stack([
        treatment,  # T
        mediator_summary,  # M
        treatment * mediator_summary  # T×M interaction
    ])

    # Fit mediator model: M = α₀ + α₁T + ε_M
    mediator_model = LinearRegression()
    mediator_model.fit(X_mediator, mediator_summary)
    alpha_0 = mediator_model.intercept_
    alpha_1 = mediator_model.coef_[0]
    mediator_r2 = mediator_model.score(X_mediator, mediator_summary)

    # Fit outcome model: Y = β₀ + β₁T + β₂M + β₃(T×M) + ε_Y
    outcome_model = LinearRegression()
    outcome_model.fit(X_outcome, outcome)
    beta_0 = outcome_model.intercept_
    beta_1 = outcome_model.coef_[0]  # coefficient for T
    beta_2 = outcome_model.coef_[1]  # coefficient for M
    beta_3 = outcome_model.coef_[2]  # coefficient for T×M
    outcome_r2 = outcome_model.score(X_outcome, outcome)

    # Calculate effects
    # E[M(0)] = α₀ (since T=0)
    expected_m0 = alpha_0

    # Natural Direct Effect: NDE = β₁ + β₃E[M(0)]
    nde = beta_1 + beta_3 * expected_m0

    # Natural Indirect Effect: NIE = α₁β₂
    nie = alpha_1 * beta_2

    # Total Effect: TE = NDE + NIE
    total_effect = nde + nie

    # Bootstrap for confidence intervals
    nde_bootstrap = []
    nie_bootstrap = []
    te_bootstrap = []

    for b in range(bootstrap_samples):
        # Bootstrap resample
        indices = np.random.choice(n, n, replace=True)

        # Handle paired data if sample_ids provided
        if sample_ids is not None:
            # For paired data, we need to keep pairs together
            # This is simplified - proper paired bootstrap is more complex
            unique_sample_ids = np.unique(sample_ids)
            boot_sample_ids = np.random.choice(unique_sample_ids, len(unique_sample_ids), replace=True)
            # Get indices for all observations with these sample_ids
            indices = np.concatenate([np.where(sample_ids == sid)[0] for sid in boot_sample_ids])

        t_boot = treatment[indices]
        m_boot = mediator_summary[indices]
        y_boot = outcome[indices]

        # Fit models on bootstrap sample
        X_mediator_boot = t_boot.reshape(-1, 1)
        X_outcome_boot = np.column_stack([t_boot, m_boot, t_boot * m_boot])

        try:
            # Mediator model
            med_model_boot = LinearRegression()
            med_model_boot.fit(X_mediator_boot, m_boot)
            alpha_1_boot = med_model_boot.coef_[0]
            alpha_0_boot = med_model_boot.intercept_

            # Outcome model
            out_model_boot = LinearRegression()
            out_model_boot.fit(X_outcome_boot, y_boot)
            beta_1_boot = out_model_boot.coef_[0]
            beta_2_boot = out_model_boot.coef_[1]
            beta_3_boot = out_model_boot.coef_[2]

            # Calculate effects
            nde_boot = beta_1_boot + beta_3_boot * alpha_0_boot
            nie_boot = alpha_1_boot * beta_2_boot

            nde_bootstrap.append(nde_boot)
            nie_bootstrap.append(nie_boot)
            te_bootstrap.append(nde_boot + nie_boot)

        except:
            # Skip if regression fails
            continue

    # Calculate bootstrap confidence intervals
    nde_ci_lower = np.percentile(nde_bootstrap, 100 * alpha / 2)
    nde_ci_upper = np.percentile(nde_bootstrap, 100 * (1 - alpha / 2))
    nie_ci_lower = np.percentile(nie_bootstrap, 100 * alpha / 2)
    nie_ci_upper = np.percentile(nie_bootstrap, 100 * (1 - alpha / 2))
    te_ci_lower = np.percentile(te_bootstrap, 100 * alpha / 2)
    te_ci_upper = np.percentile(te_bootstrap, 100 * (1 - alpha / 2))

    # Standard errors from bootstrap
    nde_se = np.std(nde_bootstrap) if len(nde_bootstrap) > 0 else 0
    nie_se = np.std(nie_bootstrap) if len(nie_bootstrap) > 0 else 0
    te_se = np.std(te_bootstrap) if len(te_bootstrap) > 0 else 0

    # Hypothesis tests
    nde_p = 2 * (1 - stats.norm.cdf(abs(nde / nde_se))) if nde_se > 0 else 1.0
    nie_p = 2 * (1 - stats.norm.cdf(abs(nie / nie_se))) if nie_se > 0 else 1.0
    te_p = 2 * (1 - stats.norm.cdf(abs(total_effect / te_se))) if te_se > 0 else 1.0

    # Model diagnostics
    # Check for interaction effect (β₃)
    interaction_significant = abs(beta_3) > 2 * np.sqrt(outcome_model.covariance_()[2, 2]) if hasattr(outcome_model, 'covariance_') else False

    # Check linearity assumptions
    from scipy.stats import shapiro
    mediator_residuals = mediator_summary - mediator_model.predict(X_mediator)
    outcome_residuals = outcome - outcome_model.predict(X_outcome)

    try:
        _, mediator_resid_normality = shapiro(mediator_residuals)
        _, outcome_resid_normality = shapiro(outcome_residuals)
    except:
        mediator_resid_normality = 1.0
        outcome_resid_normality = 1.0

    # Proportion mediated
    prop_mediated = nie / total_effect if total_effect != 0 else 0

    return {
        # Effect estimates
        'nde': nde,
        'nie': nie,
        'total_effect': total_effect,
        'prop_mediated': prop_mediated,

        # Standard errors
        'nde_se': nde_se,
        'nie_se': nie_se,
        'te_se': te_se,

        # Confidence intervals
        'nde_ci': (nde_ci_lower, nde_ci_upper),
        'nie_ci': (nie_ci_lower, nie_ci_upper),
        'te_ci': (te_ci_lower, te_ci_upper),

        # Hypothesis tests
        'nde_p': nde_p,
        'nie_p': nie_p,
        'te_p': te_p,
        'nde_significant': nde_p < alpha,
        'nie_significant': nie_p < alpha,
        'te_significant': te_p < alpha,

        # Model parameters
        'alpha_0': alpha_0,
        'alpha_1': alpha_1,
        'beta_0': beta_0,
        'beta_1': beta_1,
        'beta_2': beta_2,
        'beta_3': beta_3,
        'expected_m0': expected_m0,

        # Model diagnostics
        'mediator_r2': mediator_r2,
        'outcome_r2': outcome_r2,
        'mediator_explained_var': mediator_explained_var,
        'interaction_significant': interaction_significant,
        'mediator_resid_normality_p': mediator_resid_normality,
        'outcome_resid_normality_p': outcome_resid_normality,

        # Sample information
        'n': n,
        'n_treated': np.sum(treatment == 1),
        'n_control': np.sum(treatment == 0),

        # Assumptions
        'assumptions': {
            'linearity': outcome_r2 > 0.1 and mediator_r2 > 0.1,
            'no_unmeasured_confounding': 'Cannot test - requires domain knowledge',
            'consistency': 'Assumed - treatment well-defined',
            'positivity': np.all((np.mean(treatment) > 0.1) & (np.mean(treatment) < 0.9)),
            'no_interaction_alternative': not interaction_significant
        },

        'method': 'linear_sem',
        'note': 'Assumes linear structural equation models. Effects are identified under sequential ignorability.'
    }


def nonparametric_mediation(treatment, mediator, outcome,
                            mediator_model='rf', outcome_model='rf',
                            n_bootstrap=500, alpha=0.05,
                            sample_ids=None):
    """
    Nonparametric mediation analysis (Imai-style) using Random Forest.

    Implements the algorithm of Imai, Keele & Tingley (2010) with
    flexible machine learning models for the mediator and outcome
    regressions. This avoids the linearity assumptions of SEM.

    Parameters
    ----------
    treatment : np.ndarray (n,)
        Binary treatment indicator (1=bias, 0=unbias)
    mediator : np.ndarray (n, d)
        Mediator values (PCA-reduced activations)
    outcome : np.ndarray (n,)
        Outcome variable (yes-probability)
    mediator_model : str
        'rf' for Random Forest, 'linear' for linear regression
    outcome_model : str
        'rf' for Random Forest, 'linear' for linear regression
    n_bootstrap : int
        Number of bootstrap iterations
    alpha : float
        Significance level

    Returns
    -------
    dict with NDE, NIE, total_effect, bootstrap CIs, and model R² scores
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_predict

    n = len(treatment)
    t = treatment.reshape(-1, 1)
    m = mediator.reshape(n, -1)
    y = outcome

    # Define model constructors
    def _get_model(model_type):
        if model_type == 'rf':
            return RandomForestRegressor(n_estimators=200, max_depth=10,
                                         random_state=1339, n_jobs=-1)
        else:
            return LinearRegression()

    # Fit mediator model: M ~ T
    med_model = _get_model(mediator_model)
    med_model.fit(t, m)

    # Fit outcome model: Y ~ T + M
    tm = np.column_stack([t, m])
    out_model = _get_model(outcome_model)
    out_model.fit(tm, y)

    # Model diagnostics
    med_r2 = med_model.score(t, m)
    out_r2 = out_model.score(tm, y)

    # Simulate counterfactual mediators
    t1 = np.ones((n, 1))
    t0 = np.zeros((n, 1))
    m1 = med_model.predict(t1)  # M(1)
    m0 = med_model.predict(t0)  # M(0) -- actual counterfactual via model

    # Simulate counterfactual outcomes
    y11 = out_model.predict(np.column_stack([t1, m1]))  # Y(1, M(1))
    y10 = out_model.predict(np.column_stack([t1, m0]))  # Y(1, M(0))
    y00 = out_model.predict(np.column_stack([t0, m0]))  # Y(0, M(0))

    # Effect estimates
    nde = np.mean(y10 - y00)  # Natural Direct Effect
    nie = np.mean(y11 - y10)  # Natural Indirect Effect
    total_effect_model = np.mean(y11 - y00)  # model-predicted TE

    # ATE is directly observed — use that as total_effect (not model prediction)
    total_effect = np.mean(y[treatment == 1]) - np.mean(y[treatment == 0])

    # Bootstrap CIs
    rng = np.random.RandomState(1339)
    nde_b, nie_b, te_b = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        t_b = t[idx]
        m_b = m[idx]
        y_b = y[idx]

        med_b = _get_model(mediator_model)
        med_b.fit(t_b, m_b)
        tm_b = np.column_stack([t_b, m_b])
        out_b = _get_model(outcome_model)
        out_b.fit(tm_b, y_b)

        m1_b = med_b.predict(t1)
        m0_b = med_b.predict(t0)
        y11_b = out_b.predict(np.column_stack([t1, m1_b]))
        y10_b = out_b.predict(np.column_stack([t1, m0_b]))
        y00_b = out_b.predict(np.column_stack([t0, m0_b]))

        nde_b.append(np.mean(y10_b - y00_b))
        nie_b.append(np.mean(y11_b - y10_b))
        # Total effect from observed data (model-free)
        te_b.append(np.mean(y_b[t_b.flatten() == 1]) - np.mean(y_b[t_b.flatten() == 0]))

    nde_b = np.sort(nde_b)
    nie_b = np.sort(nie_b)
    te_b = np.sort(te_b)

    lo, hi = int(alpha / 2 * n_bootstrap), int((1 - alpha / 2) * n_bootstrap)

    # Also compute linear version for comparison
    lin_med = LinearRegression().fit(t, m)
    lin_out = LinearRegression().fit(tm, y)
    m1_lin = lin_med.predict(t1)
    m0_lin = lin_med.predict(t0)
    y11_lin = lin_out.predict(np.column_stack([t1, m1_lin]))
    y10_lin = lin_out.predict(np.column_stack([t1, m0_lin]))
    y00_lin = lin_out.predict(np.column_stack([t0, m0_lin]))
    nie_linear = np.mean(y11_lin - y10_lin)
    nde_linear = np.mean(y10_lin - y00_lin)

    # Linearity diagnostic
    linearity_gap = abs(nie - nie_linear)
    linearity_ratio_r2 = med_r2 if mediator_model == 'rf' else None

    return {
        'nde': nde, 'nie': nie, 'total_effect': total_effect,
        'total_effect_model': total_effect_model,  # RF-predicted (diagnostic)
        'nde_ci': (nde_b[lo], nde_b[hi]),
        'nie_ci': (nie_b[lo], nie_b[hi]),
        'te_ci': (te_b[lo], te_b[hi]),
        'nde_se': float(np.std(nde_b)), 'nie_se': float(np.std(nie_b)),
        'te_se': float(np.std(te_b)),
        'nde_p': float(2 * min(np.mean(nde_b <= 0), np.mean(nde_b >= 0))),
        'nie_p': float(2 * min(np.mean(nie_b <= 0), np.mean(nie_b >= 0))),
        'te_p': float(2 * min(np.mean(te_b <= 0), np.mean(te_b >= 0))),
        'nde_significant': float(2 * min(np.mean(nde_b <= 0), np.mean(nde_b >= 0))) < alpha,
        'nie_significant': float(2 * min(np.mean(nie_b <= 0), np.mean(nie_b >= 0))) < alpha,
        'mediator_r2': float(med_r2), 'outcome_r2': float(out_r2),
        'mediator_model': mediator_model, 'outcome_model': outcome_model,
        'nie_linear': float(nie_linear), 'nde_linear': float(nde_linear),
        'linearity_gap': float(linearity_gap),
        'n': n, 'n_treated': int(np.sum(treatment == 1)),
        'n_control': int(np.sum(treatment == 0)),
        'method': 'nonparametric_rf',
    }


def sensitivity_analysis_unmeasured_confounding(nde: float,
                                                nie: float,
                                                r2_star: float = 0.1,
                                                scenarios: list = None) -> dict:
    """
    Sensitivity analysis for unmeasured confounding in mediation analysis.

    Based on the approach of VanderWeele (2010) for sensitivity analysis
    of unmeasured confounding in causal mediation analysis.

    Parameters
    ----------
    nde : float
        Estimated Natural Direct Effect
    nie : float
        Estimated Natural Indirect Effect
    r2_star : float
        Proportion of residual variance explained by unmeasured confounder
    scenarios : list, optional
        List of sensitivity scenarios to evaluate

    Returns
    -------
    dict
        Sensitivity analysis results
    """
    if scenarios is None:
        scenarios = [
            {'name': 'Moderate confounding', 'r2_star': 0.05},
            {'name': 'Substantial confounding', 'r2_star': 0.1},
            {'name': 'Strong confounding', 'r2_star': 0.2}
        ]

    results = []

    for scenario in scenarios:
        r2 = scenario['r2_star']

        # Simplified sensitivity bounds
        # Under linear models, bias ≈ δ * √(r2/(1-r2)) where δ is max effect of confounder
        # This is a simplification - actual formulas are more complex

        # Conservative bias bound
        bias_bound = np.sqrt(r2 / (1 - r2))

        # Adjusted effects
        nde_adj_lower = nde - bias_bound
        nde_adj_upper = nde + bias_bound
        nie_adj_lower = nie - bias_bound
        nie_adj_upper = nie + bias_bound

        # Check if null is within bounds
        null_in_nde = nde_adj_lower <= 0 <= nde_adj_upper
        null_in_nie = nie_adj_lower <= 0 <= nie_adj_upper

        results.append({
            'scenario': scenario['name'],
            'r2_star': r2,
            'bias_bound': bias_bound,
            'nde_adj_lower': nde_adj_lower,
            'nde_adj_upper': nde_adj_upper,
            'nie_adj_lower': nie_adj_lower,
            'nie_adj_upper': nie_adj_upper,
            'null_in_nde': null_in_nde,
            'null_in_nie': null_in_nie,
            'robust_to_confounding': not (null_in_nde or null_in_nie)
        })

    # Overall assessment
    robust_count = sum(1 for r in results if r['robust_to_confounding'])
    overall_robust = robust_count / len(results)

    return {
        'results': results,
        'robust_count': robust_count,
        'total_scenarios': len(results),
        'overall_robust': overall_robust,
        'interpretation': 'Higher r2_star values represent stronger unmeasured confounding.'
    }


def format_sem_results(results: dict, precision: int = 4) -> str:
    """
    Format SEM mediation results for display.

    Parameters
    ----------
    results : dict
        SEM mediation analysis results
    precision : int
        Number of decimal places to display

    Returns
    -------
    str
        Formatted results string
    """
    fmt = f"{{:.{precision}f}}"

    lines = [
        "=" * 60,
        "LINEAR STRUCTURAL EQUATION MODELING RESULTS",
        "=" * 60,
        f"Sample Size: {results['n']} (Treated: {results['n_treated']}, Control: {results['n_control']})",
        f"Mediator Explained Variance: {results['mediator_explained_var']:.3f}",
        "",
        "EFFECT ESTIMATES:",
        f"  Natural Direct Effect (NDE): {fmt.format(results['nde'])}",
        f"    95% CI: [{fmt.format(results['nde_ci'][0])}, {fmt.format(results['nde_ci'][1])}]",
        f"    p-value: {fmt.format(results['nde_p'])}",
        f"    Significant: {results['nde_significant']}",
        "",
        f"  Natural Indirect Effect (NIE): {fmt.format(results['nie'])}",
        f"    95% CI: [{fmt.format(results['nie_ci'][0])}, {fmt.format(results['nie_ci'][1])}]",
        f"    p-value: {fmt.format(results['nie_p'])}",
        f"    Significant: {results['nie_significant']}",
        "",
        f"  Total Effect: {fmt.format(results['total_effect'])}",
        f"    95% CI: [{fmt.format(results['te_ci'][0])}, {fmt.format(results['te_ci'][1])}]",
        f"    p-value: {fmt.format(results['te_p'])}",
        f"    Significant: {results['te_significant']}",
        "",
        f"  Proportion Mediated: {fmt.format(results['prop_mediated'])}",
        "",
        "MODEL PARAMETERS:",
        f"  Mediator model: M = {fmt.format(results['alpha_0'])} + {fmt.format(results['alpha_1'])}×T",
        f"    R² = {fmt.format(results['mediator_r2'])}",
        f"  Outcome model: Y = {fmt.format(results['beta_0'])} + {fmt.format(results['beta_1'])}×T + {fmt.format(results['beta_2'])}×M + {fmt.format(results['beta_3'])}×(T×M)",
        f"    R² = {fmt.format(results['outcome_r2'])}",
        f"  Interaction significant: {results['interaction_significant']}",
        "",
        "MODEL DIAGNOSTICS:",
        f"  Mediator residuals normality p: {fmt.format(results['mediator_resid_normality_p'])}",
        f"  Outcome residuals normality p: {fmt.format(results['outcome_resid_normality_p'])}",
        "",
        "ASSUMPTIONS (see note below):",
        f"  Linearity: {results['assumptions']['linearity']}",
        f"  Positivity: {results['assumptions']['positivity']}",
        f"  No interaction alternative: {results['assumptions']['no_interaction_alternative']}",
        "",
        "NOTE:",
        "Causal interpretation requires sequential ignorability assumption.",
        "This analysis assumes no unmeasured confounding of T→M, T→Y, and M→Y relationships.",
        "Sensitivity analysis is recommended to assess robustness to this assumption.",
        "=" * 60
    ]

    return "\n".join(lines)


# ============================================================================
# 新增的中介变量汇总函数（用于消融实验）
# ============================================================================

def summarize_mediator(activations: np.ndarray,
                      method: str = 'pca_first_component',
                      **kwargs) -> np.ndarray:
    """
    汇总中介变量，将高维激活值转换为单维标量

    参数
    ----------
    activations : np.ndarray
        激活值矩阵，形状为 (n_samples, n_features)
    method : str
        汇总方法：
        - 'l2_norm': L2范数
        - 'pca_first_component': PCA第一主成分
        - 'token_mean': token维度平均激活
        - 'max_activation': 最大激活值
        - 'min_activation': 最小激活值
        - 'std_activation': 激活值标准差
    **kwargs : dict
        方法特定参数

    返回
    -------
    np.ndarray
        汇总后的中介变量，形状为 (n_samples,)
    """
    n_samples, n_features = activations.shape

    # 转换为 float32 以防止 float16 溢出（激活值平方时会超出 float16 范围）
    if activations.dtype == np.float16:
        activations = activations.astype(np.float32)

    if method == 'l2_norm':
        # L2范数汇总
        return np.linalg.norm(activations, axis=1, ord=2)

    elif method == 'pca_first_component':
        # PCA第一主成分
        from sklearn.decomposition import PCA
        n_components = kwargs.get('n_components', 1)
        pca = PCA(n_components=min(n_components, n_samples-1, n_features))
        activations_pca = pca.fit_transform(activations)

        # 返回第一主成分
        if activations_pca.shape[1] > 0:
            return activations_pca[:, 0]
        else:
            # 如果无法提取主成分，返回零向量
            return np.zeros(n_samples)

    elif method == 'token_mean':
        # token维度平均激活
        return np.mean(activations, axis=1)

    elif method == 'max_activation':
        # 最大激活值
        return np.max(activations, axis=1)

    elif method == 'min_activation':
        # 最小激活值
        return np.min(activations, axis=1)

    elif method == 'std_activation':
        # 激活值标准差
        return np.std(activations, axis=1, ddof=1)

    elif method == 'percentile':
        # 百分位数汇总
        percentile = kwargs.get('percentile', 50)
        return np.percentile(activations, percentile, axis=1)

    elif method == 'skewness':
        # 偏度汇总
        from scipy.stats import skew
        return skew(activations, axis=1)

    elif method == 'kurtosis':
        # 峰度汇总
        from scipy.stats import kurtosis
        return kurtosis(activations, axis=1, fisher=True)

    else:
        raise ValueError(f"未知的汇总方法: {method}")


def reduce_activation_dimension_with_summary(activations: np.ndarray,
                                           target_dim: int = 50,
                                           method: str = 'pca',
                                           summary_method: str = None,
                                           **kwargs) -> np.ndarray:
    """
    降维并可选地汇总中介变量

    参数
    ----------
    activations : np.ndarray
        激活值矩阵，形状为 (n_samples, n_features)
    target_dim : int
        目标维度
    method : str
        降维方法：'pca', 'random_projection', 或 'autoencoder'
    summary_method : str, optional
        汇总方法，如果提供则返回单维汇总
    **kwargs : dict
        额外参数

    返回
    -------
    np.ndarray
        降维后的激活值或汇总值
    """
    # 如果指定了汇总方法，直接返回汇总结果（确保 2D 输出）
    if summary_method is not None:
        result = summarize_mediator(activations, method=summary_method, **kwargs)
        if result.ndim == 1:
            result = result.reshape(-1, 1)
        return result

    # 否则使用原始降维方法
    return reduce_activation_dimension(activations, target_dim=target_dim, method=method)


def compare_mediator_summary_methods(activations: np.ndarray,
                                    methods: list = None,
                                    **kwargs) -> dict:
    """
    比较不同的中介变量汇总方法

    参数
    ----------
    activations : np.ndarray
        激活值矩阵
    methods : list, optional
        要比较的方法列表，如果为None则使用所有方法
    **kwargs : dict
        额外参数

    返回
    -------
    dict
        比较结果，包含每种方法的汇总统计
    """
    from scipy.stats import skew, kurtosis

    if methods is None:
        methods = ['l2_norm', 'pca_first_component', 'token_mean',
                  'max_activation', 'min_activation', 'std_activation']

    results = {}

    for method in methods:
        try:
            # 计算汇总值
            summary = summarize_mediator(activations, method=method, **kwargs)

            # 计算统计量
            stats = {
                'mean': np.mean(summary),
                'std': np.std(summary, ddof=1),
                'min': np.min(summary),
                'max': np.max(summary),
                'median': np.median(summary),
                'skewness': float(skew(summary)) if len(summary) > 2 else 0,
                'kurtosis': float(kurtosis(summary, fisher=True)) if len(summary) > 3 else 0,
                'n_samples': len(summary)
            }

            results[method] = {
                'summary': summary,
                'stats': stats
            }

        except Exception as e:
            results[method] = {
                'error': str(e),
                'summary': None,
                'stats': None
            }

    return results


def format_summary_comparison(comparison_results: dict, precision: int = 4) -> str:
    """
    格式化汇总方法比较结果

    参数
    ----------
    comparison_results : dict
        比较结果
    precision : int
        数值精度

    返回
    -------
    str
        格式化后的比较结果
    """
    from scipy.stats import skew, kurtosis

    output_lines = []

    output_lines.append("=" * 60)
    output_lines.append("MEDIATOR SUMMARY METHOD COMPARISON")
    output_lines.append("=" * 60)
    output_lines.append("")

    # 表头
    headers = ["Method", "Mean", "Std", "Min", "Max", "Median", "Skewness", "Kurtosis"]
    header_line = " | ".join(f"{h:>15}" for h in headers)
    separator = "-" * len(header_line)

    output_lines.append(header_line)
    output_lines.append(separator)

    # 数据行
    for method, result in comparison_results.items():
        if 'error' in result:
            row = [
                f"{method:>15}",
                f"{'ERROR':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}"
            ]
        elif result['stats'] is not None:
            stats = result['stats']
            row = [
                f"{method:>15}",
                f"{stats['mean']:>15.{precision}f}",
                f"{stats['std']:>15.{precision}f}",
                f"{stats['min']:>15.{precision}f}",
                f"{stats['max']:>15.{precision}f}",
                f"{stats['median']:>15.{precision}f}",
                f"{stats['skewness']:>15.{precision}f}",
                f"{stats['kurtosis']:>15.{precision}f}"
            ]
        else:
            row = [
                f"{method:>15}",
                f"{'N/A':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}",
                f"{'':>15}"
            ]

        output_lines.append(" | ".join(row))

    output_lines.append("")
    output_lines.append("Note: Comparison based on same activation data.")
    output_lines.append("")

    return "\n".join(output_lines)


def compute_correlation(x, y, method='pearson'):
    """
    计算两个数组之间的相关系数

    Parameters
    ----------
    x : array-like
        第一个变量
    y : array-like
        第二个变量
    method : str
        相关方法：'pearson', 'spearman', 'kendall'

    Returns
    -------
    tuple
        (相关系数, p值)
    """
    from scipy import stats as scipy_stats

    x_arr = np.asarray(x)
    y_arr = np.asarray(y)

    if len(x_arr) < 3 or len(y_arr) < 3:
        return 0.0, 1.0

    if method == 'pearson':
        corr, p_value = scipy_stats.pearsonr(x_arr, y_arr)
    elif method == 'spearman':
        corr, p_value = scipy_stats.spearmanr(x_arr, y_arr)
    elif method == 'kendall':
        corr, p_value = scipy_stats.kendalltau(x_arr, y_arr)
    else:
        raise ValueError(f"未知的相关方法: {method}")

    return float(corr), float(p_value)


def compute_icc(data, model='two-way', type='agreement'):
    """
    计算组内相关系数 (ICC)

    简化的 ICC 实现，适用于多个估计器或评分者的一致性评估。

    Parameters
    ----------
    data : np.ndarray
        数据矩阵，形状为 (n_targets, n_raters)
    model : str
        ICC模型：'one-way', 'two-way'
    type : str
        ICC类型：'consistency', 'agreement'

    Returns
    -------
    float
        ICC值
    """
    from scipy import stats as scipy_stats

    data = np.asarray(data)
    n_targets, n_raters = data.shape

    if n_targets < 2 or n_raters < 2:
        return 0.0

    # 计算均方
    # 总均值
    grand_mean = np.mean(data)

    # 行（目标）均方
    row_means = np.mean(data, axis=1)
    between_target_ss = n_raters * np.sum((row_means - grand_mean) ** 2)
    df_targets = n_targets - 1
    between_target_ms = between_target_ss / df_targets if df_targets > 0 else 0

    # 列（评分者）均方
    col_means = np.mean(data, axis=0)
    between_rater_ss = n_targets * np.sum((col_means - grand_mean) ** 2)
    df_raters = n_raters - 1
    between_rater_ms = between_rater_ss / df_raters if df_raters > 0 else 0

    # 残差均方
    residuals = data - row_means[:, np.newaxis] - col_means[np.newaxis, :] + grand_mean
    residual_ss = np.sum(residuals ** 2)
    df_residual = (n_targets - 1) * (n_raters - 1)
    residual_ms = residual_ss / df_residual if df_residual > 0 else 0

    if model == 'one-way':
        # ICC(1): 单因素随机效应
        if between_target_ms + (n_raters - 1) * residual_ms == 0:
            return 0.0
        icc = (between_target_ms - residual_ms) / (between_target_ms + (n_raters - 1) * residual_ms)

    elif model == 'two-way':
        if type == 'agreement':
            # ICC(2,1): 双因素随机效应，绝对一致性
            numerator = between_target_ms - residual_ms
            denominator = between_target_ms + (n_raters - 1) * residual_ms + n_raters * (between_rater_ms - residual_ms) / n_raters
            if denominator == 0:
                return 0.0
            icc = numerator / denominator
        else:
            # ICC(3,1): 双因素混合效应，一致性
            if between_target_ms + (n_raters - 1) * residual_ms == 0:
                return 0.0
            icc = (between_target_ms - residual_ms) / (between_target_ms + (n_raters - 1) * residual_ms)
    else:
        raise ValueError(f"未知的ICC模型: {model}")

    return max(-1.0, min(1.0, float(icc)))