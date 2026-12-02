"""量子誤り訂正(QEC)の最小実装: 反復符号のメモリ実験。

Stim で回路レベルのノイズつき反復符号の回路を作り、PyMatching(最小重み完全マッチング)で復号して、
物理エラー率 p に対する論理エラー率を測る。状態ベクトル法とは別の枠組み(安定化状態シミュレーション)で、
Stim は Clifford 回路を多項式時間で扱えるため、数十量子ビットの符号も扱える。

stim / pymatching は UI の QEC タブと tests/test_qec.py だけが使う。未導入なら import 時に ImportError。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import stim

NOISE_MODEL = "回路レベルの脱分極ノイズ(ゲート・リセット・測定・待機中のデータ量子ビットに、確率 p で誤り)"


def build_circuit(distance: int, rounds: int, p: float) -> stim.Circuit:
    """反復符号(符号距離 d, 症候測定 rounds 回)のメモリ実験の回路。論理 |0⟩ を保存して最後に読み出す。"""
    if distance < 3 or distance % 2 == 0:
        raise ValueError("符号距離は 3 以上の奇数にしてください")
    if rounds < 1:
        raise ValueError("測定ラウンド数は 1 以上にしてください")
    if not 0 <= p <= 0.5:
        raise ValueError("物理エラー率 p は 0〜0.5 にしてください")
    return stim.Circuit.generated(
        "repetition_code:memory", distance=distance, rounds=rounds,
        after_clifford_depolarization=p, after_reset_flip_probability=p,
        before_measure_flip_probability=p, before_round_data_depolarization=p)


def logical_error_rate(distance: int, p: float, shots: int, rounds: int | None = None, seed: int | None = None) -> float:
    """論理エラー率 = 復号後に論理量子ビットの値が間違っていた割合(全 rounds ラウンドの合計)。"""
    rounds = distance if rounds is None else rounds
    circuit = build_circuit(distance, rounds, p)
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    sampler = circuit.compile_detector_sampler(seed=seed)
    detections, observables = sampler.sample(shots, separate_observables=True)
    predictions = matching.decode_batch(detections)
    return float(np.mean(np.any(predictions != observables, axis=1)))


@dataclass
class ThresholdScan:
    ps: list[float]
    distances: list[int]
    rates: dict[int, list[float]]  # distance -> 各 p の論理エラー率
    shots: int


def threshold_scan(distances: list[int], ps: list[float], shots: int, seed: int = 0) -> ThresholdScan:
    rates = {d: [logical_error_rate(d, p, shots, seed=seed + 1000 * d + i) for i, p in enumerate(ps)] for d in distances}
    return ThresholdScan(list(ps), list(distances), rates, shots)


def estimate_crossing(scan: ThresholdScan) -> float | None:
    """最小と最大の符号距離の曲線が交わる p(線形補間)。交わらなければ None。しきい値の粗い目安に過ぎない。"""
    if len(scan.distances) < 2:
        return None
    lo, hi = scan.rates[min(scan.distances)], scan.rates[max(scan.distances)]
    diff = [h - l for h, l in zip(hi, lo)]  # 閾値より下では大きい d の方が小さい(diff < 0)
    for i in range(len(diff) - 1):
        if diff[i] < 0 <= diff[i + 1]:
            t = -diff[i] / (diff[i + 1] - diff[i])
            return scan.ps[i] + t * (scan.ps[i + 1] - scan.ps[i])
    return None


def binomial_stderr(rate: float, shots: int) -> float:
    return float(np.sqrt(max(rate * (1 - rate), 0.0) / shots))
