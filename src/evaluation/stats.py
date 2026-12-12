"""Section VIII-D Statistical Testing Plan: McNemar's Test, Effect Sizes & Power Analysis.

Tests the paper's primary paired hypothesis:
    H_0: rho(M_tuned, D_eval) >= rho(M_base, D_eval)
    H_1: rho(M_tuned, D_eval) <  rho(M_base, D_eval)
at significance level alpha = 0.05, reporting both exact/asymptotic p-values
and practical effect sizes (delta_rho, odds ratio, Cohen's g).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Sequence

from scipy import stats


@dataclass
class McNemarResult:
    """Complete paired McNemar comparison between baseline and treatment."""

    n_pairs: int
    rho_baseline: float
    rho_treatment: float
    delta_rho: float  # rho_baseline - rho_treatment (positive = escalation reduced)
    relative_reduction_pct: float
    # 2x2 paired table:
    #   both_escalate (a), base_only_escalate (b), treat_only_escalate (c), both_auto (d)
    both_escalate: int
    baseline_only_escalate: int
    treatment_only_escalate: int
    both_automated: int
    chi2_continuity_corrected: float
    p_value_two_sided_exact: float
    p_value_one_sided_reduction: float
    odds_ratio: float
    cohens_g: float
    alpha: float
    statistically_significant: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PowerAnalysisResult:
    """Sample-size sufficiency & statistical power assessment for D_eval."""

    alpha: float
    target_power: float
    expected_rho_baseline: float
    expected_rho_treatment: float
    assumed_discordance_rate: float
    required_n_eval: int
    observed_n_eval: int
    achieved_power_at_observed_n: float
    sufficient_sample_size: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def mcnemar_paired_test(
    baseline_escalated: Sequence[bool],
    treatment_escalated: Sequence[bool],
    *,
    alpha: float = 0.05,
) -> McNemarResult:
    """Execute exact & continuity-corrected McNemar's test on paired binary outcomes."""
    if len(baseline_escalated) != len(treatment_escalated):
        raise ValueError("Paired outcome vectors must have equal length.")
    n = len(baseline_escalated)
    if n == 0:
        raise ValueError("Cannot run McNemar's test on empty evaluation set.")

    a = sum(1 for b_e, t_e in zip(baseline_escalated, treatment_escalated) if b_e and t_e)
    b = sum(1 for b_e, t_e in zip(baseline_escalated, treatment_escalated) if b_e and not t_e)
    c = sum(1 for b_e, t_e in zip(baseline_escalated, treatment_escalated) if not b_e and t_e)
    d = sum(1 for b_e, t_e in zip(baseline_escalated, treatment_escalated) if not b_e and not t_e)

    rho_base = (a + b) / n
    rho_treat = (a + c) / n
    delta_rho = rho_base - rho_treat
    rel_red = (delta_rho / rho_base * 100.0) if rho_base > 0 else 0.0

    discordant = b + c
    if discordant == 0:
        chi2 = 0.0
        p_two = 1.0
        p_one = 1.0
        odds_ratio = 1.0
        cohens_g = 0.0
    else:
        chi2 = ((abs(b - c) - 1.0) ** 2) / discordant if abs(b - c) >= 1 else 0.0
        p_two = float(stats.binomtest(b, discordant, 0.5, alternative="two-sided").pvalue)
        # One-sided test for escalation reduction: b > c (baseline escalates more than treatment)
        p_one = float(stats.binomtest(b, discordant, 0.5, alternative="greater").pvalue)
        odds_ratio = (b / c) if c > 0 else float("inf")
        cohens_g = (b / discordant) - 0.5

    return McNemarResult(
        n_pairs=n,
        rho_baseline=round(rho_base, 4),
        rho_treatment=round(rho_treat, 4),
        delta_rho=round(delta_rho, 4),
        relative_reduction_pct=round(rel_red, 2),
        both_escalate=a,
        baseline_only_escalate=b,
        treatment_only_escalate=c,
        both_automated=d,
        chi2_continuity_corrected=round(chi2, 4),
        p_value_two_sided_exact=round(p_two, 6),
        p_value_one_sided_reduction=round(p_one, 6),
        odds_ratio=round(odds_ratio, 4) if math.isfinite(odds_ratio) else 9999.0,
        cohens_g=round(cohens_g, 4),
        alpha=alpha,
        statistically_significant=(p_one < alpha and delta_rho > 0),
    )


def power_analysis_mcnemar(
    *,
    rho_baseline: float,
    rho_treatment: float,
    observed_n_eval: int,
    discordance_rate: float | None = None,
    alpha: float = 0.05,
    target_power: float = 0.80,
) -> PowerAnalysisResult:
    """Connor (1987) asymptotic sample-size and power approximation for McNemar's test."""
    delta = abs(rho_baseline - rho_treatment)
    # Discordance p_disc >= |rho_base - rho_treat|
    p_disc = (
        discordance_rate
        if discordance_rate is not None
        else min(1.0, max(delta + 0.05, rho_baseline + rho_treatment - 2 * min(rho_baseline, rho_treatment) * 0.5))
    )
    p_disc = max(p_disc, delta + 1e-6)

    z_alpha = float(stats.norm.ppf(1.0 - alpha))  # one-sided alpha
    z_beta = float(stats.norm.ppf(target_power))

    if delta <= 1e-9:
        req_n = 10_000_000
        achieved = alpha
    else:
        num = (z_alpha * math.sqrt(p_disc) + z_beta * math.sqrt(max(1e-9, p_disc - delta ** 2))) ** 2
        req_n = int(math.ceil(num / (delta ** 2)))

        # Compute achieved power at observed_n_eval
        denom = math.sqrt(max(1e-9, p_disc - delta ** 2))
        z_obs = (delta * math.sqrt(max(1, observed_n_eval)) - z_alpha * math.sqrt(p_disc)) / denom
        achieved = float(stats.norm.cdf(z_obs))

    return PowerAnalysisResult(
        alpha=alpha,
        target_power=target_power,
        expected_rho_baseline=round(rho_baseline, 4),
        expected_rho_treatment=round(rho_treatment, 4),
        assumed_discordance_rate=round(p_disc, 4),
        required_n_eval=req_n,
        observed_n_eval=observed_n_eval,
        achieved_power_at_observed_n=round(achieved, 4),
        sufficient_sample_size=(observed_n_eval >= req_n),
    )
