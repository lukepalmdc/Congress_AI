"""
win_margin_by_cycle.py
Partial regression of win_margin_pct on attractiveness, faceted by FEC cycle,
coloured by party — same dark style as regression_analysis.py.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats

# ── Style (identical to regression_analysis.py) ───────────────────────────────
PARTY_COLORS = {"Democrat": "#3A7EBF", "Republican": "#C0392B"}
BG    = "#0F0F0F"
FG    = "#E8E8E8"
ACCENT = "#F5A623"
GRID  = "#2A2A2A"

sns.set_theme(style="dark")
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": "#1A1A1A",
    "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "axes.titlecolor": FG, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": FG, "ytick.color": FG, "text.color": FG,
    "font.family": "sans-serif", "font.size": 11,
    "legend.facecolor": "#1A1A1A", "legend.edgecolor": GRID,
})

# ── Load & prep ───────────────────────────────────────────────────────────────
df = pd.read_csv("scores_enriched.csv")
df = df[df["party"].isin(["Democrat", "Republican"])]
df["fec_cycle"]            = pd.to_numeric(df["fec_cycle"], errors="coerce")
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce") * 2
df["win_margin_pct"]       = pd.to_numeric(df["win_margin_pct"], errors="coerce")
df = df.dropna(subset=["attractiveness_score", "party", "fec_cycle", "win_margin_pct"])

cycles = sorted(df["fec_cycle"].unique().astype(int))
ncols  = len(cycles)
print(f"Cycles found: {cycles}  |  N={len(df)}")

# ── Figure ────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(6.5 * ncols, 7), facecolor=BG)
fig.suptitle(
    "Attractiveness vs. Win Margin by Election Cycle",
    fontsize=15, fontweight="bold", color=FG, y=1.01
)

gs = gridspec.GridSpec(1, ncols, figure=fig,
                       wspace=0.32, left=0.07, right=0.97,
                       top=0.88, bottom=0.13)

for col_idx, cycle in enumerate(cycles):
    sub = df[df["fec_cycle"] == cycle].copy()
    ax  = fig.add_subplot(gs[0, col_idx])

    # ── partial regression: residualise both axes on party ────────────────────
    resid_x = smf.ols(
        "attractiveness_score ~ C(party, Treatment('Democrat'))", data=sub
    ).fit().resid
    resid_y = smf.ols(
        "win_margin_pct ~ C(party, Treatment('Democrat'))", data=sub
    ).fit().resid

    sub = sub.copy()
    sub["_rx"] = resid_x.values
    sub["_ry"] = resid_y.values

    # ── scatter + per-party regression lines ─────────────────────────────────
    for party, grp in sub.groupby("party"):
        color = PARTY_COLORS[party]
        ax.scatter(grp["_rx"], grp["_ry"],
                   color=color, alpha=0.55, s=30, linewidths=0,
                   label=party, zorder=3)

        if len(grp) > 2:
            slope, intercept, r, p, se = stats.linregress(grp["_rx"], grp["_ry"])
            x_line = np.linspace(grp["_rx"].min(), grp["_rx"].max(), 200)
            stars  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            ax.plot(x_line, intercept + slope * x_line,
                    color=color, lw=2.2, alpha=0.9, zorder=5)
            # annotate slope + p per party
            y_anchor = 0.97 if party == "Republican" else 0.13
            ax.text(0.97, y_anchor,
                    f"{party[:3]}: β={slope:.2f}{stars}",
                    transform=ax.transAxes, ha="right",
                    va="top" if party == "Republican" else "bottom",
                    fontsize=9, color=color,
                    bbox=dict(boxstyle="round,pad=0.25",
                              facecolor="#111111", alpha=0.8))

    # ── overall regression line ───────────────────────────────────────────────
    slope_all, int_all, _, p_all, _ = stats.linregress(sub["_rx"], sub["_ry"])
    x_all = np.linspace(sub["_rx"].min(), sub["_rx"].max(), 200)
    ax.plot(x_all, int_all + slope_all * x_all,
            color=ACCENT, lw=1.8, ls="--", alpha=0.7, zorder=4, label="Overall")

    # ── overall β annotation ──────────────────────────────────────────────────
    stars_all = "***" if p_all < 0.001 else "**" if p_all < 0.01 else "*" if p_all < 0.05 else "n.s."
    # full model R² and β
    full_model = smf.ols(
        "win_margin_pct ~ attractiveness_score + C(party, Treatment('Democrat'))",
        data=sub
    ).fit()
    beta_full = full_model.params.get("attractiveness_score", np.nan)
    p_full    = full_model.pvalues.get("attractiveness_score", np.nan)
    r2        = full_model.rsquared
    stars_f   = "***" if p_full < 0.001 else "**" if p_full < 0.01 else "*" if p_full < 0.05 else "n.s."

    ax.text(0.03, 0.97,
            f"Full model\nβ={beta_full:.3f}{stars_f}\np={p_full:.3f}\nR²={r2:.3f}\nN={len(sub)}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", alpha=0.85))

    ax.set_xlabel("Attractiveness 0–10 (residualised on party)", fontsize=10, labelpad=7)
    ax.set_ylabel("Win Margin % (residualised on party)" if col_idx == 0 else "",
                  fontsize=10, labelpad=7)
    ax.set_title(f"Cycle {cycle}  (N={len(sub)})", fontsize=12,
                 fontweight="bold", pad=10)
    ax.tick_params(labelsize=9)

    if col_idx == ncols - 1:
        handles, labels_leg = ax.get_legend_handles_labels()
        leg = ax.legend(handles, labels_leg,
                        title="Party / Fit", title_fontsize=9,
                        fontsize=9, loc="lower right", markerscale=1.3)
        leg.get_title().set_color(FG)

plt.savefig("win_margin_by_cycle.png", dpi=160,
            bbox_inches="tight", facecolor=BG)
print("Saved win_margin_by_cycle.png")
plt.show()
