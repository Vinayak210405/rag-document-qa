import math

from app.evaluation.compare import compare_runs, format_comparison
from app.evaluation.stats import bootstrap_ci, sign_test_p


def test_bootstrap_deterministic_and_brackets_mean():
    vals = [0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.5, 0.5]
    m, lo, hi = bootstrap_ci(vals)
    assert (m, lo, hi) == bootstrap_ci(vals)
    assert lo <= m <= hi and lo < hi


def test_bootstrap_degenerate():
    assert bootstrap_ci([0.3] * 5) == (0.3, 0.3, 0.3)
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_consistent_improvement_excludes_zero():
    _, lo, hi = bootstrap_ci([0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.3, 0.1])
    assert lo > 0 and hi > lo


def test_sign_test_exact():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == 1.0
    assert abs(sign_test_p(8, 0) - 2 / 256) < 1e-12
    assert sign_test_p(1, 0) == 1.0  # one win is not evidence


def _run(label, rr):
    qs = [{"id": f"q{i}", "category": "c", "metrics": {"rr": v}} for i, v in enumerate(rr)]
    return {"run": {"label": label}, "config": {}, "dataset": {"version": 1, "corpus_sha256": "x"},
            "metrics": {"overall": {"n": len(rr), "mrr": sum(rr) / len(rr)},
                        "by_category": {"c": {"n": len(rr), "mrr": sum(rr) / len(rr)}}},
            "questions": qs}


def test_compare_reports_significance():
    a = _run("a", [0.2] * 10)
    b = _run("b", [0.5] * 10)
    row = compare_runs(a, b).overall[0]
    assert row.significant and row.p_sign < 0.05 and row.ci_low > 0
    assert "(significant)" in format_comparison(compare_runs(a, b))


def test_compare_noise_not_significant():
    a = _run("a", [0.5, 0.5, 0.5, 0.5])
    b = _run("b", [1.0, 0.5, 0.5, 0.5])
    row = compare_runs(a, b).overall[0]
    assert row.delta > 0 and not row.significant
    assert "not significant" in format_comparison(compare_runs(a, b))
