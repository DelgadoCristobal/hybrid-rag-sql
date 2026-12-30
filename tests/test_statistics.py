import numpy as np

from hybrid_rag_sql.evaluation.statistics import apply_holm, compare_paired, holm_adjust, rank_biserial_kerby


def test_rank_biserial_kerby_extreme_and_zero():
    assert rank_biserial_kerby(np.array([1.0, 2.0, 3.0])) == 1.0
    assert rank_biserial_kerby(np.array([-1.0, -2.0])) == -1.0
    assert rank_biserial_kerby(np.array([0.0, 0.0])) == 0.0


def test_holm_adjust_monotonic_and_bounded():
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj == [0.03, 0.06, 0.06]
    assert all(0.0 <= p <= 1.0 for p in adj)


def test_compare_paired_zero_variance_and_apply_holm():
    same = compare_paired([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], "recall_at_5")
    assert same["p_value"] == 1.0
    assert same["significant"] is False

    win = compare_paired([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "mrr")
    assert win["mean_delta"] == 1.0
    assert win["effect_size_r"] == 1.0

    adjusted = apply_holm([same, win])
    assert adjusted[1]["p_value_holm"] < 0.05
    assert adjusted[1]["significant"] is True
