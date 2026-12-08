"""Render a clean Bob-style benchmark comparison chart (MTP + No-Draft + summary table)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

DEPTHS = ["1k", "2k", "4k", "8k", "16k"]
X = list(range(len(DEPTHS)))

# Median of 3 reps per depth, 256 output tokens, batch 1, greedy (--follow, --lookup 0), q8_0/q8_0 KV,
# embedded blk.40 MTP (Q5_K), RTX 4070 Ti SUPER (16 GB, Windows).
MTP_DATA = {
    "InsanelyBiasedRusty_Strata": [134.7, 127.6, 125.9, 129.2, 130.3],
    "PolyStrata":                 [129.7, 131.7, 120.0, 136.9, 139.9],
    "InsanelyBiasedStrata (old)": [109.8, 101.2,  94.7, 101.8,  99.5],
}

NODRAFT_DATA = {
    "InsanelyBiasedRusty_Strata": [107.2, 105.7, 103.2, 107.0, 105.0],
    "PolyStrata":                 [102.8,  99.8,  94.1, 101.6, 101.0],
    "InsanelyBiasedStrata (old)": [ 93.7,  83.7,  81.7,  84.4,  83.9],
}

STYLES = {
    "InsanelyBiasedRusty_Strata": dict(color="#d9264b", marker="o", ms=7.0, lw=2.5, zorder=5),
    "PolyStrata":                 dict(color="#1b7f79", marker="s", ms=6.2, lw=2.0, zorder=4),
    "InsanelyBiasedStrata (old)": dict(color="#6d8a22", marker="v", ms=6.2, lw=1.8, zorder=3),
}

TABLE_ROWS = [
    ("InsanelyBiasedRusty_Strata", "0156e13",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP",      [134.7, 127.6, 125.9, 129.2, 130.3]),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "MTP",      [129.7, 131.7, 120.0, 136.9, 139.9]),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "MTP",      [109.8, 101.2,  94.7, 101.8,  99.5]),
    ("InsanelyBiasedRusty_Strata", "0156e13",  "UD-IQ4_NL", "q8_0 / q8_0", "No-draft", [107.2, 105.7, 103.2, 107.0, 105.0]),
    ("PolyStrata",                 "4918713",  "UD-IQ4_NL", "q8_0 / q8_0", "No-draft", [102.8,  99.8,  94.1, 101.6, 101.0]),
    ("InsanelyBiasedStrata (old)", "3604824b", "UD-IQ4_NL", "q8_0 / q8_0", "No-draft", [ 93.7,  83.7,  81.7,  84.4,  83.9]),
]


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.9,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
    })

    fig = plt.figure(figsize=(13.5, 9.2), dpi=220, facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.08, 0.92], hspace=0.60, wspace=0.14,
                  left=0.065, right=0.975, top=0.872, bottom=0.060)

    # Top-left title block (Bob style)
    fig.text(0.032, 0.955, "Code · Python source and coding questions",
             fontsize=15.5, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.032, 0.922, "Qwen4-35B-A3B on one RTX 4070 Ti SUPER (16 GB · Windows)",
             fontsize=12.5, fontweight="bold", color="#222222", ha="left", va="top")

    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1], sharey=ax_l)

    for ax, title, data in [(ax_l, "MTP", MTP_DATA), (ax_r, "No-Draft", NODRAFT_DATA)]:
        ax.set_facecolor("white")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#111111", pad=10)
        for name, vals in data.items():
            ax.plot(X, vals, label=name, **STYLES[name])
        ax.set_xticks(X)
        ax.set_xticklabels(DEPTHS, fontsize=9.5)
        ax.set_xlabel("Input depth (tokens)", fontsize=10, color="#222222", labelpad=6)
        ax.set_ylim(60, 155)
        ax.set_yticks(range(60, 160, 20))
        ax.grid(axis="y", color="#e5e7eb", linestyle="-", linewidth=0.85, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#d1d5db")
        ax.spines["bottom"].set_color("#9ca3af")
        ax.tick_params(axis="both", length=3.5, color="#9ca3af")

    ax_l.set_ylabel("Decode speed (tokens/s)", fontsize=10.5, color="#222222", labelpad=8)
    plt.setp(ax_r.get_yticklabels(), visible=True)

    # Centered horizontal legend under the two plots
    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.515, 0.458),
               ncol=3, frameon=False, fontsize=10.2, handlelength=2.6, columnspacing=2.2)

    # Settings / sidecar highlight note (echoing Bob's settings callout above the table)
    fig.text(0.032, 0.402, "Benchmark controls & Q8_0 sidecar check",
             fontsize=10.2, fontweight="bold", color="#111111", ha="left", va="top")
    fig.text(0.032, 0.374,
             "default settings   --kv q8_0   --lookup 0   --follow (locked continuation)     |     "
             "4k Q8_0 MTP sidecar: InsanelyBiasedRusty_Strata 127.9 vs PolyStrata 122.8 tok/s",
             fontsize=9.2, family="DejaVu Sans Mono", color="#333333", ha="left", va="top")

    # Summary table
    ax_t = fig.add_subplot(gs[1, :])
    ax_t.axis("off")

    col_labels = ["Engine", "Version / commit", "Weight quant", "KV cache (K / V)", "Draft",
                  "1k", "2k", "4k", "8k", "16k"]
    col_widths = [0.215, 0.115, 0.105, 0.115, 0.085, 0.073, 0.073, 0.073, 0.073, 0.073]

    # Precompute column winners per draft group (MTP = rows 0..2, No-draft = rows 3..5)
    winners: dict[tuple[int, int], bool] = {}
    for g0, g1 in [(0, 3), (3, 6)]:
        for ci in range(5):
            best = max(TABLE_ROWS[r][5][ci] for r in range(g0, g1))
            for r in range(g0, g1):
                if TABLE_ROWS[r][5][ci] == best:
                    winners[(r, ci)] = True

    cell_text = []
    for eng, ver, quant, kv, dr, vals in TABLE_ROWS:
        cell_text.append([eng, ver, quant, kv, dr] + [f"{v:.1f}" for v in vals])

    tbl = ax_t.table(
        cellText=cell_text,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="upper center",
        bbox=[-0.035, 0.04, 1.035, 0.78],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.4)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        cell.set_linewidth(0.7)
        cell.PAD = 0.04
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
            if row_idx == 2:
                cell.set_edgecolor("#9ca3af")
                cell.set_linewidth(1.0)
            align = "right" if c >= 5 else "left"
            weight = "bold" if (c == 0 and is_rusty) or (c >= 5 and winners.get((row_idx, c - 5), False)) else "normal"
            color = "#b91c3c" if (c == 0 and is_rusty) else "#111111"
            if c == 1:
                cell.set_text_props(family="DejaVu Sans Mono", fontsize=8.8, color="#4b5563", ha=align)
            else:
                cell.set_text_props(weight=weight, color=color, ha=align)

    # Footer (Bob style)
    fig.text(0.032, 0.025,
             "Median of 3 reps per depth · 256 output tokens · batch 1 · greedy (--follow, --lookup 0) · "
             "prefill excluded · bold = fastest per depth/mode · 1k = 1,024 tokens.",
             fontsize=8.6, color="#6b7280", ha="left", va="bottom")

    out_path = Path(r"C:\Users\Travis\bob-tree\projects\InsanelyBiasedRusty_Strata\runs\bench-qwen4-20261208\qwen4_rusty_vs_poly.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)

    art_path = Path(r"C:\Users\Travis\.gemini\antigravity\brain\f5451bf6-625f-4bfe-b069-a980d54577c5\qwen4_rusty_vs_poly.png")
    shutil.copy2(out_path, art_path)
    print(f"Saved: {out_path}")
    print(f"Copied: {art_path}")


if __name__ == "__main__":
    main()
