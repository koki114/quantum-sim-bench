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
