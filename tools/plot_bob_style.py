"""Render a clean 4-panel Bob-style benchmark chart (MTP Decode + No-Draft Decode + Prefill PP + MTP Wall Clock)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

DEPTHS = ["1k", "2k", "4k", "8k", "16k"]
X = list(range(len(DEPTHS)))

# Phase 4.1.1 (0e32a97): Interleaved median of 5 reps at 4k & 16k (3 reps at 1k, 2k, 8k), 256 output tokens, batch 1,
# greedy (--follow, --lookup 0), q8_0/q8_0 KV, embedded blk.40 MTP (Q5_K), RTX 4070 Ti SUPER (16 GB, Windows).
MTP_DATA = {
    "InsanelyBiasedRusty_Strata": [141.2, 141.2, 136.4, 146.3, 143.0],
    "PolyStrata":                 [126.0, 133.5, 123.9, 136.4, 135.3],
    "InsanelyBiasedStrata (old)": [107.3, 102.7,  91.3,  90.2,  95.7],
}

NODRAFT_DATA = {
    "InsanelyBiasedRusty_Strata": [108.1, 104.2, 100.8, 102.7, 108.3],
    "PolyStrata":                 [ 96.8, 100.4,  94.8, 100.0, 102.0],
    "InsanelyBiasedStrata (old)": [ 91.8,  83.6,  81.2,  84.9,  85.2],
}

# MTP Prefill / Prompt Processing speed (tok/s, higher is better; matches MTP Wall Clock runs)
PP_MTP_DATA = {
    "InsanelyBiasedRusty_Strata": [1046, 1882, 2626, 3236, 3543],
    "PolyStrata":                 [ 948, 1839, 2668, 3542, 3889],
    "InsanelyBiasedStrata (old)": [ 935, 1388, 1263, 1221, 1190],
}

# Total end-to-end wall clock (seconds, lower is better: load + prefill + 256 decode tokens)
WALL_MTP_DATA = {
    "InsanelyBiasedRusty_Strata": [ 9.52,  9.60, 10.26, 10.86, 13.17],
    "PolyStrata":                 [10.67, 10.74, 11.47, 11.88, 13.72],
    "InsanelyBiasedStrata (old)": [10.10, 10.63, 12.80, 16.23, 23.33],
}

STYLES = {
    "InsanelyBiasedRusty_Strata": dict(color="#d9264b", marker="o", ms=6.8, lw=2.5, zorder=5),
    "PolyStrata":                 dict(color="#1b7f79", marker="s", ms=6.0, lw=2.0, zorder=4),
    "InsanelyBiasedStrata (old)": dict(color="#6d8a22", marker="v", ms=6.0, lw=1.8, zorder=3),
}

# (Engine, commit, quant, kv, mode_label, values, lower_is_better, fmt)
TABLE_ROWS = [
    ("InsanelyBiasedRusty_Strata", "0e32a97",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Decode (tok/s)", [141.2, 141.2, 136.4, 146.3, 143.0], False, "{:.1f}"),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Decode (tok/s)", [126.0, 133.5, 123.9, 136.4, 135.3], False, "{:.1f}"),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "MTP Decode (tok/s)", [107.3, 102.7,  91.3,  90.2,  95.7], False, "{:.1f}"),
    ("InsanelyBiasedRusty_Strata", "0e32a97",  "UD-IQ4_NL", "q8_0 / q8_0", "No-Draft (tok/s)",   [108.1, 104.2, 100.8, 102.7, 108.3], False, "{:.1f}"),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "No-Draft (tok/s)",   [ 96.8, 100.4,  94.8, 100.0, 102.0], False, "{:.1f}"),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "No-Draft (tok/s)",   [ 91.8,  83.6,  81.2,  84.9,  85.2], False, "{:.1f}"),
    ("InsanelyBiasedRusty_Strata", "0e32a97",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Prefill (PP)",   [ 1046,  1882,  2626,  3236,  3543], False, "{:,.0f}"),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Prefill (PP)",   [  948,  1839,  2668,  3542,  3889], False, "{:,.0f}"),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "MTP Prefill (PP)",   [  935,  1388,  1263,  1221,  1190], False, "{:,.0f}"),
    ("InsanelyBiasedRusty_Strata", "0e32a97",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Wall (s)",       [ 9.52,  9.60, 10.26, 10.86, 13.17], True,  "{:.2f}s"),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP Wall (s)",       [10.67, 10.74, 11.47, 11.88, 13.72], True,  "{:.2f}s"),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "MTP Wall (s)",       [10.10, 10.63, 12.80, 16.23, 23.33], True,  "{:.2f}s"),
]


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.set_xticks(X)
    ax.set_xticklabels(DEPTHS, fontsize=9.5)
    ax.set_xlabel("Input depth (tokens)", fontsize=9.8, color="#222222", labelpad=4)
    ax.grid(axis="y", color="#e5e7eb", linestyle="-", linewidth=0.85, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.tick_params(axis="both", length=3.5, color="#9ca3af")


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.9,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
    })

    fig = plt.figure(figsize=(15.4, 13.8), dpi=220, facecolor="white")

    # Top-left title block (Bob style)
    fig.text(0.028, 0.978, "Code · Python source and coding questions",
             fontsize=16.5, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.028, 0.952, "Qwen4-35B-A3B on one RTX 4070 Ti SUPER (16 GB · Windows)",
             fontsize=12.6, fontweight="bold", color="#222222", ha="left", va="top")

    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.16,
                  left=0.062, right=0.975, top=0.910, bottom=0.455)

    ax_mtp = fig.add_subplot(gs[0, 0])
    ax_nd = fig.add_subplot(gs[0, 1], sharey=ax_mtp)
    ax_pp = fig.add_subplot(gs[1, 0])
    ax_wall = fig.add_subplot(gs[1, 1])

    # Row 0: Decode speed panels
    for ax, title, data in [
        (ax_mtp, "MTP Decode", MTP_DATA),
        (ax_nd, "No-Draft Decode", NODRAFT_DATA),
    ]:
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#111111", pad=8)
        for name, vals in data.items():
            ax.plot(X, vals, label=name, **STYLES[name])
        style_axes(ax)
        ax.set_ylim(60, 160)
        ax.set_yticks(range(60, 165, 20))
        ax.set_ylabel("Decode speed (tokens/s)", fontsize=10.0, color="#222222", labelpad=6)
    plt.setp(ax_nd.get_yticklabels(), visible=True)

    # Row 1 Left: Prefill (PP)
    ax_pp.set_title("MTP Prefill / PP (higher is better)", loc="left", fontsize=11.5, fontweight="bold", color="#111111", pad=8)
    for name, vals in PP_MTP_DATA.items():
        ax_pp.plot(X, vals, label=name, **STYLES[name])
    style_axes(ax_pp)
    ax_pp.set_ylim(500, 4200)
    ax_pp.set_yticks(range(1000, 4500, 1000))
    ax_pp.set_ylabel("Prefill speed (tokens/s)", fontsize=10.0, color="#222222", labelpad=6)

    # Row 1 Right: End-to-end wall clock
    ax_wall.set_title("MTP Wall Clock (lower is better)", loc="left", fontsize=11.5, fontweight="bold", color="#111111", pad=8)
    for name, vals in WALL_MTP_DATA.items():
        ax_wall.plot(X, vals, label=name, **STYLES[name])
    style_axes(ax_wall)
    ax_wall.set_ylim(8, 25)
    ax_wall.set_yticks(range(8, 26, 4))
    ax_wall.set_ylabel("End-to-end wall time (s)", fontsize=10.0, color="#222222", labelpad=6)

    # Centered horizontal legend cleanly below the 2x2 plots
    handles, labels = ax_mtp.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.515, 0.415),
               ncol=3, frameon=False, fontsize=10.4, handlelength=2.6, columnspacing=2.4)

    # Phase 4.1.1 verified summary callout
    fig.text(0.028, 0.382, "Phase 4.1.1 verified results (15-0 non-overlapping decode & wall-clock sweep vs PolyStrata · 149.3 tok/s 4k unfollowed w/ GPU picks)",
             fontsize=10.1, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.028, 0.363,
             "MTP: 5/5 (+5.7% to +12.1%)  |  No-draft: 5/5 (+2.7% to +11.7%)  |  Wall: 5/5 (-0.55s to -1.21s)  |  PP: Rusty +2.3%..+10.3% (1k-2k), Poly +1.6%..+9.8% (4k-16k)",
             fontsize=8.3, family="DejaVu Sans Mono", color="#333333", ha="left", va="top")

    # Summary table (12 rows across 4 grouped sections)
    ax_t = fig.add_axes([0.028, 0.044, 0.947, 0.302])
    ax_t.axis("off")

    col_labels = ["Engine", "Commit", "Weight quant", "KV cache (K / V)", "Metric",
                  "1k", "2k", "4k", "8k", "16k"]
    col_widths = [0.210, 0.080, 0.095, 0.110, 0.140, 0.073, 0.073, 0.073, 0.073, 0.073]

    winners: dict[tuple[int, int], bool] = {}
    for g0, g1 in [(0, 3), (3, 6), (6, 9), (9, 12)]:
        low = TABLE_ROWS[g0][6]
        for ci in range(5):
            vals_col = [TABLE_ROWS[r][5][ci] for r in range(g0, g1)]
            best = min(vals_col) if low else max(vals_col)
            for r in range(g0, g1):
                if TABLE_ROWS[r][5][ci] == best:
                    winners[(r, ci)] = True

    cell_text = []
    for eng, ver, quant, kv, mode, vals, _low, fmt in TABLE_ROWS:
        cell_text.append([eng, ver, quant, kv, mode] + [fmt.format(v) for v in vals])

    tbl = ax_t.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="upper center",
        bbox=[0.0, 0.0, 1.0, 1.0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        cell.set_linewidth(0.7)
        cell.PAD = 0.032
        if r == 0:
            cell.set_facecolor("#f3f4f6")
            cell.set_text_props(weight="bold", color="#111111", ha="right" if c >= 5 else "left")
            cell.visible_edges = "TB"
            cell.set_edgecolor("#9ca3af")
            cell.set_linewidth(1.0)
        else:
            row_idx = r - 1
            is_rusty = TABLE_ROWS[row_idx][0] == "InsanelyBiasedRusty_Strata"
            bg = "#fff5f7" if is_rusty else ("#fafafa" if row_idx % 2 == 1 else "white")
            cell.set_facecolor(bg)
            cell.visible_edges = "B"
            if row_idx in (2, 5, 8):
                cell.set_edgecolor("#9ca3af")
                cell.set_linewidth(1.0)
            align = "right" if c >= 5 else "left"
            weight = "bold" if (c == 0 and is_rusty) or (c >= 5 and winners.get((row_idx, c - 5), False)) else "normal"
            color = "#b91c3c" if (c == 0 and is_rusty) else "#111111"
            if c == 1:
                cell.set_text_props(family="DejaVu Sans Mono", fontsize=8.5, color="#4b5563", ha=align)
            else:
                cell.set_text_props(weight=weight, color=color, ha=align)

    # Footer (Bob style)
    fig.text(0.028, 0.015,
             "Interleaved median (5 reps at 4k & 16k; 3 reps at 1k, 2k, 8k; Old PP 3 reps) · 256 output tokens · batch 1 · greedy (--follow, --lookup 0; GPU picks off under --follow) · "
             "wall clock = load + prefill + 256 decode · bold = best.",
             fontsize=8.2, color="#6b7280", ha="left", va="bottom")

    out_path = Path(r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata\runs\qwen4_rusty_vs_poly_phase4_1_1_pp.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)

    art_path = Path(r"C:\Users\Travis\.gemini\antigravity\brain\f5451bf6-625f-4bfe-b069-a980d54577c5\qwen4_rusty_vs_poly_phase4_1_1_pp.png")
    shutil.copy2(out_path, art_path)
    print(f"Saved: {out_path}")
    print(f"Copied: {art_path}")


if __name__ == "__main__":
    main()
