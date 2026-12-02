"""回路を 1 ゲートずつ実行し、各ステップ直後の状態を記録する(回路図のホバー表示・ステップ表示用)。"""
from __future__ import annotations

import math

import numpy as np

from . import statevector as sv
from .circuits import Circuit, Gate


def simulate_steps(circuit: Circuit, basis_index: int = 0) -> list[np.ndarray]:
    """長さ len(circuit)+1 のリスト。[0] は初期状態、[k] は k 番目のゲートを実行した直後の状態(平らな配列)。"""
    psi = sv.initial_state(circuit.n_qubits, basis_index)
    out = [np.ascontiguousarray(psi).reshape(-1).copy()]
    for g in circuit.gates:
        psi = sv.apply_gate(psi, g)
        out.append(np.ascontiguousarray(psi).reshape(-1).copy())
    return out


def gate_label(g: Gate) -> str:
    """回路図に書くゲート名。角度は度で表示する。"""
    name = g.name.upper()
    if g.params:
        return f"{name}({math.degrees(g.params[0]):.0f}°)"
    return name


def amplitude_text(a: complex) -> str:
    """振幅を「大きさ ∠ 位相[π]」で表す。"""
    mag, ph = abs(a), math.atan2(a.imag, a.real) / math.pi
    return f"{mag:.3f}∠{ph:+.2f}π"


def describe_state(state: np.ndarray, n: int, top: int = 8, split_after: int | None = None) -> list[tuple[str, float, str]]:
    """確率の大きい順に (ビット列, 確率, 振幅の文字列) を返す。確率がほぼ 0 のものは除く。
    split_after を指定すると、ビット列をその位置で " | " で区切る(符号の例で、データ量子ビットと補助量子ビットを分ける)。"""
    probs = np.abs(state) ** 2
    idx = np.lexsort((np.arange(len(probs)), -np.round(probs, 12)))
    rows = []
    for i in idx[:top]:
        if probs[i] < 1e-9:
            break
        b = sv.bitstring(int(i), n)
        if split_after:
            b = b[:split_after] + " | " + b[split_after:]
        rows.append((b, float(probs[i]), amplitude_text(complex(state[i]))))
    return rows


def count_nonzero(state: np.ndarray) -> int:
    return int(np.count_nonzero(np.abs(state) ** 2 >= 1e-9))
