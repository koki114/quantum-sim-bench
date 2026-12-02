"""グラフ生成。入力の DataFrame/配列の値をそのままプロットする(加工しない)。

色だけに頼らないよう、系列ごとにマーカー形状・線種・バーの模様も変えている。
"""
import math

import numpy as np
import plotly.graph_objects as go

BLUE, ORANGE, GRAY, GREEN = "#2a6fdb", "#c25e00", "#666666", "#1b7f5c"
SYMBOLS = ["circle", "diamond", "square", "triangle-up"]


def _layout(fig, title, xt, yt, **kw):
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, legend=dict(orientation="h", y=-0.25),
                      font=dict(size=14), margin=dict(l=10, r=10, t=60, b=10), **kw)
    return fig


def probability_chart(labels, theory, sampled, shots):
    fig = go.Figure()
    fig.add_bar(x=labels, y=theory, name="理論確率(シミュレーション結果 |α|²)", marker_color=BLUE)
    fig.add_bar(x=labels, y=sampled, name=f"測定頻度({shots:,} 回のサンプリング)", marker_color=ORANGE,
                marker_pattern_shape="/")
    # ラベルは "000" のような文字列。軸の型を自動判定にすると数値 0 と解釈され、桁が消えるため category を明示する
    fig = _layout(fig, "測定確率の分布(確率の高い順)", "ビット列(左端が 0 番の量子ビット)", "確率(0〜1)", barmode="group")
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(labels))
    return fig


def phase_chart(n, state):
    """複素振幅の位相 arg(α_y) を y ごとに表示(振幅がほぼ 0 の点は除く)。"""
    idx = np.nonzero(np.abs(state) > 1e-9)[0]
    fig = go.Figure(go.Scatter(x=idx, y=np.angle(state[idx]), mode="markers", name="位相 arg(α_y)",
                               marker=dict(color=GREEN, symbol="diamond", size=9)))
    return _layout(fig, "複素振幅の位相", f"基底状態の番号 y(0〜{2**n - 1})", "位相 [rad](−π〜π)")


def time_chart(df):
    fig = go.Figure()
    fig.add_scatter(x=df["qubits"], y=df["time_mean_s"], mode="lines+markers", name="平均(エラーバー=標準偏差)",
                    line_color=BLUE, marker_symbol="circle", error_y=dict(type="data", array=df["time_std_s"]))
    fig.add_scatter(x=df["qubits"], y=df["time_median_s"], mode="markers", name="中央値",
                    marker=dict(color=ORANGE, symbol="diamond", size=9))
    fig = _layout(fig, "回路規模と回路の計算時間(実測)", "量子ビット数 n", "秒(対数軸)", yaxis_type="log")
    fig.update_yaxes(dtick=1, exponentformat="power")  # 目盛りを 10 のべき乗だけにして読みやすくする
    return fig


def memory_chart(df):
    fig = go.Figure()
    fig.add_scatter(x=df["qubits"], y=df["peak_mem_bytes_measured"], mode="lines+markers",
                    name="実測ピーク(tracemalloc)", line_color=ORANGE, marker_symbol="circle")
    fig.add_scatter(x=df["qubits"], y=df["statevector_bytes_theory"], mode="lines+markers",
                    name="理論値 16·2ⁿ バイト(状態ベクトル本体)", line=dict(color=GRAY, dash="dash"),
                    marker_symbol="square")
    fig = _layout(fig, "メモリ使用量: 実測と理論値", "量子ビット数 n", "バイト(対数軸)", yaxis_type="log")
    fig.update_yaxes(dtick=1, exponentformat="power")
    return fig


def cv_chart(df):
    fig = go.Figure(go.Scatter(x=df["qubits"], y=df["time_cv"] * 100, mode="lines+markers", name="変動係数",
                               line_color=BLUE, marker_symbol="diamond"))
    return _layout(fig, "反復間のばらつき(変動係数)", "量子ビット数 n", "標準偏差 ÷ 平均 [%]")


def memory_scaling_chart(ns, bytes_theory, ram_bytes, max_qubits):
    fig = go.Figure()
    fig.add_scatter(x=list(ns), y=list(bytes_theory), mode="lines+markers", name="状態ベクトル本体の理論メモリ",
                    line_color=BLUE, marker_symbol="circle")
    fig.add_hline(y=ram_bytes, line_dash="dash", line_color=GRAY,
                  annotation_text="実行環境の搭載メモリ(参考)", annotation_position="top left")
    fig.add_vline(x=max_qubits, line_dash="dot", line_color=ORANGE,
                  annotation_text=f"このアプリの上限 n={max_qubits}", annotation_position="bottom right")
    fig = _layout(fig, "量子ビット数とメモリ(理論値)", "量子ビット数 n", "バイト(対数軸)", yaxis_type="log")
    fig.update_yaxes(dtick=2, exponentformat="power")
    return fig


def sweep_wall_chart(summary):
    """workers ごとに、threads 別の経過時間の中央値と最小〜最大の範囲。"""
    fig = go.Figure()
    for k, (t, g) in enumerate(summary.groupby("threads")):
        g = g.sort_values("workers")
        fig.add_scatter(x=g["workers"], y=g["wall_s_median"], mode="lines+markers", name=f"スレッド数 {t}",
                        marker_symbol=SYMBOLS[k % 4],
                        error_y=dict(type="data", symmetric=False, array=g["wall_s_max"] - g["wall_s_median"],
                                     arrayminus=g["wall_s_median"] - g["wall_s_min"]))
    return _layout(fig, "4 ジョブ全体の経過時間(中央値、線=最小〜最大、3 ラウンド)", "ワーカー数", "秒",
                   xaxis=dict(tickvals=sorted(summary["workers"].unique())))


def sweep_job_chart(summary, nmax):
    fig = go.Figure()
    for k, (t, g) in enumerate(summary.groupby("threads")):
        g = g.sort_values("workers")
        fig.add_scatter(x=g["workers"], y=g["circuit_nmax_s_median_of_rounds"], mode="lines+markers",
                        name=f"スレッド数 {t}", marker_symbol=SYMBOLS[k % 4])
    return _layout(fig, f"1 ジョブあたりの回路の計算時間(n={nmax}、中央値)", "ワーカー数", "秒",
                   xaxis=dict(tickvals=sorted(summary["workers"].unique())))


def qec_chart(scan):
    """物理エラー率 p と論理エラー率の関係(両対数)。0 は対数軸に描けないので除く。点線は「誤り訂正なし」の目安 y=x。"""
    fig = go.Figure()
    for i, d in enumerate(scan.distances):
        pts = [(p, r) for p, r in zip(scan.ps, scan.rates[d]) if r > 0]
        if pts:
            fig.add_scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="lines+markers", name=f"符号距離 d={d}",
                            marker_symbol=SYMBOLS[i % len(SYMBOLS)])
    fig.add_scatter(x=scan.ps, y=scan.ps, mode="lines", name="目安: 論理 = 物理(y=x)", line=dict(color=GRAY, dash="dot"))
    fig = _layout(fig, "物理エラー率と論理エラー率(両対数)", "物理エラー率 p", "論理エラー率")
    fig.update_xaxes(type="log")
    fig.update_yaxes(type="log")
    return fig


def _state_hover(head: str, state, n, split_after=None, top=8) -> str:
    """ホバーに出す文章: 見出し + 確率の大きい順の基底状態(確率・振幅)。"""
    from qsimbench import trace
    rows = trace.describe_state(state, n, top, split_after)
    total = trace.count_nonzero(state)
    lines = [f"<b>{head}</b>", f"この直後の状態(確率が 0 でない基底状態: {total} 個)"]
    lines += [f"|{b}⟩  確率 {p:.3f}   振幅 {a}" for b, p, a in rows]
    if total > len(rows):
        lines.append(f"… ほか {total - len(rows)} 個")
    return "<br>".join(lines)


def circuit_figure(circuit, states, labels=None, basis_index=0, split_after=None, max_gates=60):
    """量子回路図。ゲートや量子ビットの初期状態にカーソルを合わせると、そこまで実行した直後の状態が出る。

    states[k] は k 番目のゲート直後の状態(states[0] は初期状態)。上が量子ビット 0 番。
    """
    from qsimbench import trace
    n = circuit.n_qubits
    gates = circuit.gates[:max_gates]
    G = len(gates)
    fig = go.Figure()
    for q in range(n):  # 量子ビットの線
        fig.add_scatter(x=[-0.3, G + 0.6], y=[q, q], mode="lines", line=dict(color=GRAY, width=1.5), hoverinfo="skip",
                        showlegend=False)
    # 初期状態
    bits = format(basis_index, f"0{n}b")
    fig.add_scatter(x=[-0.55] * n, y=list(range(n)), mode="text", text=[f"|{b}⟩" for b in bits], textfont=dict(size=13),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[-0.55], y=[-0.55], mode="markers+text", text=["初期状態"], textposition="middle right",
                    marker=dict(size=14, color=BLUE, symbol="circle-open"), textfont=dict(size=11),
                    hovertext=[_state_hover("初期状態(ゲートを 1 つも実行する前)", states[0], n, split_after)],
                    hoverinfo="text", showlegend=False)
    single_x, single_y, single_t, single_h, sub_x, sub_y, sub_t = [], [], [], [], [], [], []
    dot_x, dot_y, dot_h, tgt_x, tgt_y, tgt_h, swp_x, swp_y, swp_h = [], [], [], [], [], [], [], [], []
    for k, g in enumerate(gates, start=1):
        name = trace.gate_label(g)
        head = f"ステップ {k}/{len(circuit.gates)}: {name} を {', '.join(f'q{q}' for q in g.qubits)} に実行"
        if labels:
            head += f"<br>{labels[k - 1]}"
        h = _state_hover(head, states[k], n, split_after)
        if g.name in ("cx",):
            c, t = g.qubits
            fig.add_scatter(x=[k, k], y=[c, t], mode="lines", line=dict(color=GRAY, width=1.5), hoverinfo="skip", showlegend=False)
            dot_x.append(k); dot_y.append(c); dot_h.append(h); tgt_x.append(k); tgt_y.append(t); tgt_h.append(h)
        elif g.name == "cp":
            c, t = g.qubits
            fig.add_scatter(x=[k, k], y=[c, t], mode="lines", line=dict(color=GRAY, width=1.5), hoverinfo="skip", showlegend=False)
            dot_x += [k, k]; dot_y += [c, t]; dot_h += [h, h]
            sub_x.append(k + 0.3); sub_y.append(min(c, t) - 0.25); sub_t.append(f"{math.degrees(g.params[0]):.0f}°")
        elif g.name == "swap":
            a, b = g.qubits
            fig.add_scatter(x=[k, k], y=[a, b], mode="lines", line=dict(color=GRAY, width=1.5), hoverinfo="skip", showlegend=False)
            swp_x += [k, k]; swp_y += [a, b]; swp_h += [h, h]
        else:
            q = g.qubits[0]
            single_x.append(k); single_y.append(q); single_t.append(g.name.upper()); single_h.append(h)
            if g.params:
                sub_x.append(k); sub_y.append(q + 0.36); sub_t.append(f"{math.degrees(g.params[0]):.0f}°")
    fig.add_scatter(x=single_x, y=single_y, mode="markers+text", text=single_t, textfont=dict(size=12, color="#111111"),
                    marker=dict(symbol="square", size=34, color="#ffffff", line=dict(color=BLUE, width=2)),
                    hovertext=single_h, hoverinfo="text", showlegend=False)
    fig.add_scatter(x=dot_x, y=dot_y, mode="markers", marker=dict(symbol="circle", size=11, color=BLUE),
                    hovertext=dot_h, hoverinfo="text", showlegend=False)
    fig.add_scatter(x=tgt_x, y=tgt_y, mode="markers", marker=dict(symbol="circle-cross-open", size=26, color=BLUE,
                    line=dict(width=2)), hovertext=tgt_h, hoverinfo="text", showlegend=False)
    fig.add_scatter(x=swp_x, y=swp_y, mode="markers", marker=dict(symbol="x", size=16, color=BLUE, line=dict(width=2)),
                    hovertext=swp_h, hoverinfo="text", showlegend=False)
    fig.add_scatter(x=sub_x, y=sub_y, mode="text", text=sub_t, textfont=dict(size=10, color=ORANGE), hoverinfo="skip",
                    showlegend=False)
    fig.update_xaxes(range=[-1.2, G + 0.9], showgrid=False, zeroline=False, showticklabels=False, fixedrange=True)
    fig.update_yaxes(range=[n - 0.4, -0.9], tickvals=list(range(n)), ticktext=[f"q{q}" for q in range(n)],
                     showgrid=False, zeroline=False, fixedrange=True)
    fig.update_layout(height=max(220, 70 * n + 70), width=max(640, 56 * G + 140), margin=dict(l=10, r=10, t=10, b=10),
                      hoverlabel=dict(align="left", font_size=13), font=dict(size=13),
                      plot_bgcolor="rgba(0,0,0,0)")
    return fig
