"""3 量子ビットのビット反転符号を、状態ベクトルシミュレータで 1 ステップずつ動かす教材。

量子ビット 0,1,2 がデータ、3,4 が症候用の補助量子ビット。
  1. RY(θ) で論理状態 α|0⟩+β|1⟩ を 0 番に用意(α=cos(θ/2), β=sin(θ/2))
  2. CX(0→1), CX(0→2) で符号化: α|000⟩+β|111⟩
  3. 指定した量子ビットに X(ビット反転)誤りを入れる
  4. 症候測定: 補助 3 に q0⊕q1、補助 4 に q1⊕q2 のパリティを CX で写す
  5. 症候から誤りの位置を推定して X で訂正(状態の中身は測らない)
症候の読み出しは、ここでは確定した基底状態(補助量子ビットの値)から読んでいる。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import statevector as sv
from .circuits import Circuit, Gate

N_QUBITS = 5
# 症候 (補助3, 補助4) → 誤りが起きたと推定するデータ量子ビット
SYNDROME_TABLE = {(0, 0): None, (1, 0): 0, (1, 1): 1, (0, 1): 2}


@dataclass
class BitflipDemo:
    circuit: Circuit
    labels: list[str]          # ゲートごとの説明(circuit.gates と同じ長さ)
    syndrome: tuple[int, int]
    corrected_qubit: int | None
    fidelity: float            # 訂正後のデータ量子ビットと、理想の符号化状態 α|000⟩+β|111⟩ の一致度(0〜1)
    alpha: float
    beta: float
    errors: tuple[int, ...]


def _read_syndrome(state: np.ndarray) -> tuple[int, int]:
    """補助量子ビットの値を読む。誤りが X だけなら確定した値になるので、確率が最大の基底状態から読む。"""
    probs = np.abs(state) ** 2
    anc = probs.reshape(8, 4).sum(axis=0)  # 補助(3,4)の 4 通りの確率
    if anc.max() < 1 - 1e-9:
        raise ValueError("症候が確定していません")
    k = int(anc.argmax())
    return (k >> 1) & 1, k & 1


def run(theta_deg: float, errors: tuple[int, ...] = ()) -> BitflipDemo:
    if any(q not in (0, 1, 2) for q in errors) or len(set(errors)) != len(errors):
        raise ValueError("誤りを入れる量子ビットは、0〜2 の重複しない組にしてください")
    theta = math.radians(theta_deg)
    gates: list[Gate] = [Gate("ry", (0,), (theta,)), Gate("cx", (0, 1)), Gate("cx", (0, 2))]
    labels = ["論理状態の準備: α|0⟩+β|1⟩ を 0 番に置く", "符号化(1/2): 0 番の値を 1 番に写す", "符号化(2/2): 0 番の値を 2 番に写す → α|000⟩+β|111⟩"]
    for q in sorted(errors):
        gates.append(Gate("x", (q,)))
        labels.append(f"誤り: {q} 番のビットが反転")
    gates += [Gate("cx", (0, 3)), Gate("cx", (1, 3)), Gate("cx", (1, 4)), Gate("cx", (2, 4))]
    labels += ["症候(1/4): 0 番を補助 3 に写す", "症候(2/4): 1 番を補助 3 に足す(補助 3 = q0⊕q1)",
               "症候(3/4): 1 番を補助 4 に写す", "症候(4/4): 2 番を補助 4 に足す(補助 4 = q1⊕q2)"]
    state = sv.simulate(Circuit(N_QUBITS, tuple(gates)))
    syn = _read_syndrome(state)
    fix = SYNDROME_TABLE[syn]
    if fix is not None:
        gates.append(Gate("x", (fix,)))
        labels.append(f"訂正: 症候 {syn} から {fix} 番の誤りと推定し、X で戻す")
    circuit = Circuit(N_QUBITS, tuple(gates))
    final = sv.simulate(circuit)
    anc_value = syn[0] * 2 + syn[1]
    data = final.reshape(8, 4)[:, anc_value]  # 補助が確定しているので、データ部分の 8 成分を取り出せる
    alpha, beta = math.cos(theta / 2), math.sin(theta / 2)
    ideal = np.zeros(8, dtype=complex)
    ideal[0], ideal[7] = alpha, beta
    fid = float(abs(np.vdot(ideal, data)) ** 2)
    return BitflipDemo(circuit, labels, syn, fix, fid, alpha, beta, tuple(sorted(errors)))
