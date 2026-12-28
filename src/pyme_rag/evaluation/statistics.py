"""Paired non-parametric statistics (Wilcoxon signed-rank, Kerby r, Holm-Bonferroni, bootstrap CI)."""
from typing import Any, Dict, List, Optional
import numpy as np
import scipy.stats as stats


def rank_biserial_kerby(deltas: np.ndarray) -> float:
    """Matched-pairs rank-biserial r (Kerby): (W+ - W-) / (W+ + W-) over non-zero |delta|."""
    d = np.asarray(deltas, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    return (w_pos - w_neg) / (w_pos + w_neg)


def holm_adjust(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values in original order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def compare_paired(
    control: List[float],
    treatment: List[float],
    metric: str,
    *,
    alpha: float = 0.05,
    bootstrap_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-sided Wilcoxon test, Kerby effect size, and bootstrap 95% CI of mean delta."""
    if len(control) != len(treatment):
        raise ValueError("control and treatment must have equal length.")
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    mask = np.isfinite(c) & np.isfinite(t)
    c, t = c[mask], t[mask]
    deltas = t - c
    n = len(deltas)
    if n < 3:
        return {"metric": metric, "n": n, "error": "Sample size too small (n < 3)"}

    mean_delta = float(np.mean(deltas))
    if int(np.sum(np.abs(deltas) > 1e-9)) == 0:
        return {
            "metric": metric,
            "n": n,
            "mean_control": round(float(np.mean(c)), 4),
            "mean_treatment": round(float(np.mean(t)), 4),
            "mean_delta": 0.0,
            "p_value": 1.0,
            "effect_size_r": 0.0,
            "ci_95": (0.0, 0.0),
            "significant": False,
        }

    w_res = stats.wilcoxon(t, c, alternative="two-sided", zero_method="wilcox")
    p_val = float(w_res.pvalue)
    boot = np.random.default_rng(seed).choice(deltas, size=(bootstrap_resamples, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "metric": metric,
        "n": n,
        "mean_control": round(float(np.mean(c)), 4),
        "mean_treatment": round(float(np.mean(t)), 4),
        "mean_delta": round(mean_delta, 4),
        "p_value": round(p_val, 6),
        "effect_size_r": round(rank_biserial_kerby(deltas), 4),
        "ci_95": (round(float(ci_lo), 4), round(float(ci_hi), 4)),
        "significant": bool(p_val < alpha),
    }


def apply_holm(results: List[Dict[str, Any]], alpha: float = 0.05) -> List[Dict[str, Any]]:
    valid = [r for r in results if "p_value" in r]
    if not valid:
        return results
    adjusted = holm_adjust([r["p_value"] for r in valid])
    for r, adj in zip(valid, adjusted):
        r["p_value_holm"] = round(adj, 6)
        r["significant"] = bool(adj < alpha)
    return results
