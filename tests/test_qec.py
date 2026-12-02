import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")
from qsimbench import qec  # noqa: E402


def test_no_noise_gives_zero_logical_error():
    assert qec.logical_error_rate(3, 0.0, 500, seed=1) == 0.0


def test_below_threshold_larger_distance_is_better():
    p = 0.01
    r3 = qec.logical_error_rate(3, p, 20000, seed=1)
    r7 = qec.logical_error_rate(7, p, 20000, seed=2)
    assert r7 < r3


def test_above_threshold_larger_distance_is_not_better():
    p = 0.15
    r3 = qec.logical_error_rate(3, p, 5000, seed=1)
    r7 = qec.logical_error_rate(7, p, 5000, seed=2)
    assert r7 > r3 * 0.9  # 閾値より上では改善しない(統計誤差の余裕を見る)


def test_seed_reproducible_and_input_validation():
    assert qec.logical_error_rate(3, 0.05, 2000, seed=5) == qec.logical_error_rate(3, 0.05, 2000, seed=5)
    for bad in ((4, 3, 0.01), (3, 0, 0.01), (3, 3, 0.9)):
        with pytest.raises(ValueError):
            qec.build_circuit(*bad)


def test_crossing_is_found_between_scan_points():
    s = qec.threshold_scan([3, 7], [0.01, 0.04, 0.08, 0.15], 5000, seed=3)
    c = qec.estimate_crossing(s)
    assert c is not None and 0.01 < c < 0.15
