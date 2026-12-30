"""Paired non-parametric statistics (exact McNemar, Wilcoxon, Kerby r, Holm-Bonferroni, cluster bootstrap CI)."""
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple
import numpy as np
import scipy.stats as stats

ZERO_TOL: float = 1e-9


def rank_biserial_kerby(deltas: np.ndarray, *, zero_tol: float = ZERO_TOL) -> float:
    """Matched-pairs rank-biserial r (Kerby): (W+ - W-) / (W+ + W-) over |delta| > zero_tol."""
    d = np.asarray(deltas, dtype=float)
    d = d[np.abs(d) > zero_tol]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_pos = float(ranks[d > zero_tol].sum())
    w_neg = float(ranks[d < -zero_tol].sum())
    denom = w_pos + w_neg
    return (w_pos - w_neg) / denom if denom > 0.0 else 0.0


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


def _is_binary_values(c: np.ndarray, t: np.ndarray, *, zero_tol: float = ZERO_TOL) -> bool:
    c_bin = np.all((np.abs(c) <= zero_tol) | (np.abs(c - 1.0) <= zero_tol))
    t_bin = np.all((np.abs(t) <= zero_tol) | (np.abs(t - 1.0) <= zero_tol))
    return bool(c_bin and t_bin)


def _is_binary_metric_name(metric: str) -> bool:
    m = (metric or "").lower()
    return any(tok in m for tok in ("recall", "hit", "exact", "accuracy", "match"))


def _bootstrap_ci(
    deltas: np.ndarray,
    *,
    groups: Optional[Sequence[Hashable]],
    alpha: float,
    bootstrap_resamples: int,
    seed: int,
) -> Tuple[Tuple[float, float], str, Optional[int]]:
    rng = np.random.default_rng(seed)
    n = len(deltas)

    if groups is None:
        boot = rng.choice(deltas, size=(bootstrap_resamples, n), replace=True).mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return (round(float(ci_lo), 4), round(float(ci_hi), 4)), "observation", None

    cluster_map: Dict[Hashable, List[float]] = {}
    for g, d in zip(groups, deltas):
        cluster_map.setdefault(g, []).append(float(d))

    cluster_sums = np.asarray([sum(vals) for vals in cluster_map.values()], dtype=float)
    cluster_sizes = np.asarray([len(vals) for vals in cluster_map.values()], dtype=float)
    n_clusters = int(len(cluster_sums))

    idx = rng.integers(0, n_clusters, size=(bootstrap_resamples, n_clusters))
    boot = cluster_sums[idx].sum(axis=1) / cluster_sizes[idx].sum(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (round(float(ci_lo), 4), round(float(ci_hi), 4)), "cluster", n_clusters


def compare_paired(
    control: Sequence[float],
    treatment: Sequence[float],
    metric: str,
    *,
    alpha: float = 0.05,
    bootstrap_resamples: int = 5000,
    seed: int = 42,
    metric_type: str = "auto",
    groups: Optional[Sequence[Hashable]] = None,
) -> Dict[str, Any]:
    """Paired statistical comparison using exact McNemar (binary) or Wilcoxon + Kerby r (continuous) with bootstrap CI."""
    if len(control) != len(treatment):
        raise ValueError("control and treatment must have equal length.")
    if groups is not None and len(groups) != len(control):
        raise ValueError("groups must have the same length as control and treatment.")
    if metric_type not in {"auto", "binary", "continuous"}:
        raise ValueError(f"Unsupported metric_type {metric_type!r}; expected 'auto', 'binary', or 'continuous'.")

    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    mask = np.isfinite(c) & np.isfinite(t)
    c, t = c[mask], t[mask]
    filtered_groups: Optional[List[Hashable]] = (
        [g for g, keep in zip(groups, mask) if keep] if groups is not None else None
    )

    deltas = t - c
    n = len(deltas)

    is_bin_vals = _is_binary_values(c, t, zero_tol=ZERO_TOL) if n > 0 else False
    if metric_type == "binary":
        if n > 0 and not is_bin_vals:
            raise ValueError(f"Binary metric {metric!r} received non-binary values.")
        use_mcnemar = filtered_groups is None
    elif metric_type == "continuous":
        use_mcnemar = False
    else:
        use_mcnemar = filtered_groups is None and is_bin_vals and _is_binary_metric_name(metric)

    is_clustered = filtered_groups is not None
    test_name = "wilcoxon_cluster" if is_clustered else ("mcnemar_exact" if use_mcnemar else "wilcoxon")
    boot_unit = "cluster" if is_clustered else "observation"

    cluster_means: Optional[np.ndarray] = None
    n_clusters: Optional[int] = None
    if is_clustered:
        cluster_map: Dict[Hashable, List[float]] = {}
        for g, d in zip(filtered_groups, deltas):
            cluster_map.setdefault(g, []).append(float(d))
        cluster_means = np.asarray([float(np.mean(vals)) for vals in cluster_map.values()], dtype=float)
        n_clusters = int(len(cluster_means))

    if n < 3 or (n_clusters is not None and n_clusters < 3):
        err_msg = (
            "Sample size too small (n_clusters < 3)"
            if (n_clusters is not None and n_clusters < 3)
            else "Sample size too small (n < 3)"
        )
        err_out: Dict[str, Any] = {
            "metric": metric,
            "n": n,
            "test": test_name,
            "bootstrap_unit": boot_unit,
            "error": err_msg,
        }
        if n_clusters is not None:
            err_out["n_clusters"] = n_clusters
        return err_out

    mean_control = round(float(np.mean(c)), 4)
    mean_treatment = round(float(np.mean(t)), 4)
    mean_delta = float(np.mean(deltas))
    clean_deltas = np.where(np.abs(deltas) <= ZERO_TOL, 0.0, deltas)

    if is_clustered and cluster_means is not None:
        clean_cluster_deltas = np.where(np.abs(cluster_means) <= ZERO_TOL, 0.0, cluster_means)
        has_nonzero = int(np.sum(np.abs(clean_cluster_deltas) > ZERO_TOL)) > 0
    else:
        clean_cluster_deltas = None
        has_nonzero = int(np.sum(np.abs(clean_deltas) > ZERO_TOL)) > 0

    if not has_nonzero:
        zero_out: Dict[str, Any] = {
            "metric": metric,
            "n": n,
            "test": test_name,
            "bootstrap_unit": boot_unit,
            "mean_control": mean_control,
            "mean_treatment": mean_treatment,
            "mean_delta": 0.0,
            "p_value": 1.0,
            "effect_size_r": 0.0,
            "ci_95": (0.0, 0.0),
            "significant": False,
        }
        if use_mcnemar:
            zero_out["discordant_b"] = 0
            zero_out["discordant_c"] = 0
        if n_clusters is not None:
            zero_out["n_clusters"] = n_clusters
        return zero_out

    b = 0
    c_disc = 0
    if is_clustered and clean_cluster_deltas is not None:
        w_res = stats.wilcoxon(clean_cluster_deltas, alternative="two-sided", zero_method="wilcox")
        p_val = float(w_res.pvalue)
        effect_r = rank_biserial_kerby(clean_cluster_deltas, zero_tol=ZERO_TOL)
    elif use_mcnemar:
        b = int(np.sum((t > 0.5) & (c <= 0.5)))
        c_disc = int(np.sum((t <= 0.5) & (c > 0.5)))
        n_disc = b + c_disc
        p_val = float(stats.binomtest(k=b, n=n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
        effect_r = (b - c_disc) / n_disc if n_disc > 0 else 0.0
    else:
        w_res = stats.wilcoxon(clean_deltas, alternative="two-sided", zero_method="wilcox")
        p_val = float(w_res.pvalue)
        effect_r = rank_biserial_kerby(clean_deltas, zero_tol=ZERO_TOL)

    ci_95, boot_unit, n_clusters = _bootstrap_ci(
        clean_deltas,
        groups=filtered_groups,
        alpha=alpha,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    out: Dict[str, Any] = {
        "metric": metric,
        "n": n,
        "test": test_name,
        "bootstrap_unit": boot_unit,
        "mean_control": mean_control,
        "mean_treatment": mean_treatment,
        "mean_delta": round(mean_delta, 4),
        "p_value": round(p_val, 6),
        "effect_size_r": round(effect_r, 4),
        "ci_95": ci_95,
        "significant": bool(p_val < alpha),
    }
    if use_mcnemar:
        out["discordant_b"] = b
        out["discordant_c"] = c_disc
    if n_clusters is not None:
        out["n_clusters"] = n_clusters
    return out


def apply_holm(results: Sequence[Dict[str, Any]], alpha: float = 0.05) -> List[Dict[str, Any]]:
    """Apply Holm-Bonferroni correction without mutating input dicts; returns a new list of dicts."""
    copied = [dict(r) for r in results]
    valid_indices = [idx for idx, r in enumerate(copied) if "p_value" in r]
    if not valid_indices:
        return copied
    adjusted = holm_adjust([float(copied[idx]["p_value"]) for idx in valid_indices])
    for idx, adj in zip(valid_indices, adjusted):
        copied[idx]["p_value_holm"] = round(adj, 6)
        copied[idx]["significant"] = bool(adj < alpha)
    return copied
