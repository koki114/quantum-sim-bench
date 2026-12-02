"""資料(quantum_basics.tex)用の図を、アプリと同じ実装から生成する。実行: python docs/tex/make_figures.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from qsimbench import qec  # noqa: E402

plt.rcParams["font.family"] = "Meiryo"
plt.rcParams["axes.unicode_minus"] = False

# 図1: メモリ 16*2^n
n = np.arange(1, 36)
fig, ax = plt.subplots(figsize=(5.6, 3.4))
ax.semilogy(n, 16 * 2.0 ** n, "o-", ms=3)
for g, lab in ((2**30, "1 GiB"), (16 * 2**30, "16 GiB"), (2**40, "1 TiB")):
    ax.axhline(g, color="gray", ls=":", lw=0.8)
    ax.text(1.5, g * 1.3, lab, fontsize=8, color="gray")
ax.set_xlabel("量子ビット数 n"); ax.set_ylabel("状態ベクトルのメモリ [バイト]")
ax.set_title("状態ベクトル法のメモリ 16×2ⁿ バイト")
fig.tight_layout(); fig.savefig(HERE / "fig_memory.png", dpi=200)

# 図2: 反復符号の閾値
ps = [0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.15]
scan = qec.threshold_scan([3, 5, 7], ps, 20000, seed=11)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for d, m in zip(scan.distances, "osD"):
    pts = [(p, r) for p, r in zip(ps, scan.rates[d]) if r > 0]
    ax.loglog(*zip(*pts), m + "-", ms=4, label=f"d={d}")
ax.loglog(ps, ps, ":", color="gray", label="論理 = 物理")
c = qec.estimate_crossing(scan)
if c:
    ax.axvline(c, color="red", lw=0.8, ls="--"); ax.text(c * 1.05, 2e-3, f"交点 ≈ {c:.3f}", color="red", fontsize=8)
ax.set_xlabel("物理エラー率 p"); ax.set_ylabel("論理エラー率"); ax.legend(fontsize=8)
ax.set_title("反復符号(回路レベルノイズ, 各点20000ショット)")
fig.tight_layout(); fig.savefig(HERE / "fig_threshold.png", dpi=200)
print("crossing", c)
for d in scan.distances:
    print(d, [round(r, 4) for r in scan.rates[d]])


# ---- 図3・4: 回路図(アプリの回路データから描く) ----
import math  # noqa: E402

from qsimbench import bitflip, circuits  # noqa: E402


def draw_circuit(circ, fname, labels_in=None, figw=None, mark=None):
    n, G = circ.n_qubits, len(circ.gates)
    fig, ax = plt.subplots(figsize=(figw or (0.62 * G + 1.6), 0.62 * n + 0.6))
    for q in range(n):
        ax.plot([-0.4, G + 0.4], [q, q], color="gray", lw=1)
        ax.text(-0.9, q, f"q{q}", ha="right", va="center", fontsize=9)
        if labels_in:
            ax.text(-0.5, q, labels_in[q], ha="right", va="center", fontsize=8)
    for k, g in enumerate(circ.gates, start=1):
        if g.name == "cx" or g.name == "cp":
            c, t = g.qubits
            ax.plot([k, k], [c, t], color="gray", lw=1)
            ax.plot(k, c, "o", color="#2a6fdb", ms=5)
            if g.name == "cx":
                ax.plot(k, t, "o", mfc="white", mec="#2a6fdb", ms=13, mew=1.5)
                ax.plot([k - 0.17, k + 0.17], [t, t], color="#2a6fdb", lw=1.5)
                ax.plot([k, k], [t - 0.17, t + 0.17], color="#2a6fdb", lw=1.5)
            else:
                ax.plot(k, t, "o", color="#2a6fdb", ms=5)
                ax.text(k + 0.12, min(c, t) - 0.22, f"{math.degrees(g.params[0]):.0f}°", fontsize=7, color="#c25e00")
        elif g.name == "swap":
            a, b = g.qubits
            ax.plot([k, k], [a, b], color="gray", lw=1)
            ax.plot([k, k], [a, b], "x", color="#2a6fdb", ms=8, mew=2)
        else:
            q = g.qubits[0]
            ax.text(k, q, g.name.upper(), ha="center", va="center", fontsize=8,
                    bbox=dict(boxstyle="square,pad=0.35", fc="white", ec="#2a6fdb", lw=1.5))
            if g.params:
                ax.text(k, q + 0.42, f"{math.degrees(g.params[0]):.0f}°", ha="center", fontsize=6, color="#c25e00")
    if mark:
        for k, text in mark.items():
            ax.annotate(text, (k, -0.65), ha="center", fontsize=8, color="red")
    ax.set_xlim(-2.0, G + 0.6); ax.set_ylim(n - 0.4, -1.0); ax.axis("off")
    fig.tight_layout(); fig.savefig(HERE / fname, dpi=200); plt.close(fig)


draw_circuit(circuits.qft(3), "fig_qft3.png", labels_in=["|0>", "|1>", "|1>"])  # 入力 x=3 -> |011> (0 番が左端)
demo = bitflip.run(60, (1,))
draw_circuit(demo.circuit, "fig_bitflip.png", labels_in=["|0>"] * 5, mark={4: "誤り(X)", 5: "症候", 9: "訂正"})
