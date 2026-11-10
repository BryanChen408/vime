import pytest
import rl_dashboard


def row(rid, n, passed, median=1.2, valid=3, high=0):
    return {"round": rid, "n": n, "speedup_summary": {"threshold": 1.1, "above_target": passed,
            "median": median, "valid_n": valid, "above_10": high}}


def test_attainment_uses_all_sessions_and_three_round_weighted_smoothing():
    result = rl_dashboard.round_speedup_series([row(3, 10, 0), row(0, 10, 5),
                                                row(2, 20, 10), row(1, 100, 10)])
    assert result['x'] == [0, 1, 2, 3]
    assert result['rate'] == [50, 10, 50, 0]
    assert result['trend'] == pytest.approx([50, 100*15/110, 100*25/130, 100*20/130])


def test_missing_cache_is_not_zero_and_no_success_has_no_median_point():
    result = rl_dashboard.round_speedup_series([
        {'round': 0, 'n': 128, 'rows': []}, row(1, 128, 0, median=None, valid=0),
        row(2, 128, 1, median=.5, valid=3, high=1)])
    assert result['x'] == [1, 2]
    assert result['rate'] == pytest.approx([0, 100/128])
    assert result['median_x'] == [2] and result['median'] == [.5]
    assert result['above_10'] == [0, 1]
