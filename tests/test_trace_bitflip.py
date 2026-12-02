import numpy as np
import pytest

from qsimbench import bitflip, circuits, statevector as sv, trace


@pytest.mark.parametrize("kind,n", [("ghz", 4), ("qft", 3), ("random", 4)])
def test_steps_start_initial_end_equals_simulate(kind, n):
    c = circuits.build(kind, n, 3, 1)
    steps = trace.simulate_steps(c, 1 if kind == "qft" else 0)
    assert len(steps) == len(c) + 1
    assert np.allclose(steps[-1], sv.simulate(c, 1 if kind == "qft" else 0))
    assert all(np.isclose(np.sum(np.abs(s) ** 2), 1) for s in steps)


def test_qft_basis_input_is_uniform_with_phase_2pi_xy_over_N():
    n, x = 3, 3
    final = trace.simulate_steps(circuits.qft(n), x)[-1]
    assert np.allclose(np.abs(final) ** 2, 1 / 8)
    y = np.arange(8)
    expected = np.exp(2j * np.pi * x * y / 8) / np.sqrt(8)
    assert np.allclose(final, expected)  # 解説文の式そのもの


def test_cp_gates_do_not_change_probabilities_for_basis_input():
    c = circuits.qft(3)
    steps = trace.simulate_steps(c, 5)
    for k, g in enumerate(c.gates, start=1):
        if g.name == "cp":
            assert np.allclose(np.abs(steps[k]) ** 2, np.abs(steps[k - 1]) ** 2)


def test_describe_state_orders_by_probability_and_splits():
    st = np.zeros(8, dtype=complex)
    st[0], st[7] = 0.6, 0.8
    rows = trace.describe_state(st, 3, 8, split_after=2)
    assert [r[0] for r in rows] == ["11 | 1", "00 | 0"] and abs(rows[0][1] - 0.64) < 1e-12


@pytest.mark.parametrize("err,syn,fix", [((), (0, 0), None), ((0,), (1, 0), 0), ((1,), (1, 1), 1), ((2,), (0, 1), 2)])
def test_single_error_is_corrected_exactly(err, syn, fix):
    for theta in (0, 37, 60, 90, 150):
        d = bitflip.run(theta, err)
        assert d.syndrome == syn and d.corrected_qubit == fix and np.isclose(d.fidelity, 1)


def test_double_error_causes_logical_error_with_fidelity_4a2b2():
    d = bitflip.run(60, (0, 1))
    assert d.corrected_qubit == 2 and np.isclose(d.fidelity, 4 * d.alpha**2 * d.beta**2)
    assert np.isclose(bitflip.run(90, (0, 1)).fidelity, 1)  # α=β のとき論理 X は状態を変えない


def test_labels_match_gates_and_input_validation():
    d = bitflip.run(60, (1,))
    assert len(d.labels) == len(d.circuit)
    for bad in ((3,), (0, 0)):
        with pytest.raises(ValueError):
            bitflip.run(60, bad)
