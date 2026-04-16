"""
regression_analysis.py
OLS models predicting win_margin_pct, total_funding, individual_itemized
from attractiveness_score, controlling for party and fec_cycle.

Outputs:
  - regression_plot.png   stylish seaborn figure
  - regression_results.md markdown table of coefficients
"""

import warnings
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
import gender_guesser.detector as gender

# ── 0. Style ──────────────────────────────────────────────────────────────────
PARTY_COLORS = {"Democrat": "#3A7EBF", "Republican": "#C0392B", "Independent": "#8E44AD"}
BG      = "#0F0F0F"
FG      = "#E8E8E8"
ACCENT  = "#F5A623"
GRID    = "#2A2A2A"

sns.set_theme(style="dark")
plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    "#1A1A1A",
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   FG,
    "axes.titlecolor":   FG,
    "axes.grid":         True,
    "grid.color":        GRID,
    "grid.linewidth":    0.6,
    "xtick.color":       FG,
    "ytick.color":       FG,
    "text.color":        FG,
    "font.family":       "sans-serif",
    "font.size":         11,
    "legend.facecolor":  "#1A1A1A",
    "legend.edgecolor":  GRID,
})

# ── 1. Load & prep data ───────────────────────────────────────────────────────
df = pd.read_csv("scores_enriched.csv")
df = df[df["party"].isin(["Democrat", "Republican"])]
df["fec_cycle"]            = pd.to_numeric(df["fec_cycle"], errors="coerce")
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce")

# Scale to 10-point rating
df["attractiveness_score"] = df["attractiveness_score"] * 2

# ── Infer gender from first name ──────────────────────────────────────────────
detector = gender.Detector()

def extract_first_name(name):
    if pd.isna(name):
        return None
    name = re.sub(r"[^A-Za-z\s]", "", name)
    return name.split()[0]

def infer_gender(name):
    first = extract_first_name(name)
    if not first:
        return "Unknown"
    g = detector.get_gender(first)
    if g in ["male", "mostly_male"]:
        return "Male"
    elif g in ["female", "mostly_female"]:
        return "Female"
    return "Unknown"

df["name"]   = df["frame"].str.replace("_", " ").str.replace(".jpg", "", regex=False)
df["gender"] = df["name"].apply(infer_gender)
df = df[df["gender"].isin(["Male", "Female"])]

df = df.dropna(subset=["attractiveness_score", "party", "fec_cycle"])

print(f"N after cleaning: {len(df)}  "
      f"(D={df['party'].eq('Democrat').sum()}, R={df['party'].eq('Republican').sum()}, "
      f"M={df['gender'].eq('Male').sum()}, F={df['gender'].eq('Female').sum()})")

# ── 2. Fit OLS models ─────────────────────────────────────────────────────────
OUTCOMES = {
    "win_margin_pct":    ("Win Margin",        "%",   1,        False),
    "total_funding":     ("Total Funding",     "$M",  1e6,      True),
    "individual_itemized":("Indiv. Itemized",  "$M",  1e6,      True),
}
# columns: label, unit, scale_divisor, log_transform

formula_base = "attractiveness_score + C(party, Treatment('Democrat')) + C(gender, Treatment('Male')) + fec_cycle"

fitted = {}
for col, (label, unit, scale, log_flag) in OUTCOMES.items():
    sub = df.dropna(subset=[col]).copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub.dropna(subset=[col])
    if log_flag:
        sub = sub[sub[col] > 0]
        sub["_y"] = np.log(sub[col])
        y_col = "_y"
    else:
        sub["_y"] = sub[col]
        y_col = "_y"

    model  = smf.ols(f"_y ~ {formula_base}", data=sub).fit()

    # partial regression: residuals of y ~ controls and x ~ controls
    controls = "C(party, Treatment('Democrat')) + C(gender, Treatment('Male')) + fec_cycle"
    resid_y  = smf.ols(f"_y ~ {controls}", data=sub).fit().resid
    resid_x  = smf.ols(f"attractiveness_score ~ {controls}", data=sub).fit().resid

    fitted[col] = dict(
        model=model, sub=sub, label=label, unit=unit,
        scale=scale, log=log_flag,
        resid_x=resid_x, resid_y=resid_y,
        n=len(sub),
    )
    print(f"\n{'─'*55}")
    print(f"{label}  (N={len(sub)}, R²={model.rsquared:.3f})")
    print(model.summary2().tables[1][["Coef.", "Std.Err.", "t", "P>|t|"]].to_string())

# ── 3. Figure ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 13), facecolor=BG)
fig.suptitle(
    "Does Attractiveness Predict Congressional Success?\n"
    "Partial regressions controlling for party & FEC cycle",
    fontsize=15, fontweight="bold", color=FG, y=0.97
)

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    hspace=0.48, wspace=0.35,
    top=0.90, bottom=0.10,
    left=0.07, right=0.97
)

for col_idx, (col, d) in enumerate(fitted.items()):
    ax = fig.add_subplot(gs[0, col_idx])

    # scatter coloured by party
    for party, grp in d["sub"].groupby("party"):
        mask = grp.index
        ax.scatter(
            d["resid_x"][mask], d["resid_y"][mask],
            color=PARTY_COLORS.get(party, FG),
            alpha=0.55, s=28, linewidths=0,
            label=party, zorder=3
        )

    # OLS line through residuals
    xr = d["resid_x"].values
    yr = d["resid_y"].values
    slope, intercept, *_ = stats.linregress(xr, yr)
    x_line = np.linspace(xr.min(), xr.max(), 200)
    ax.plot(x_line, intercept + slope * x_line,
            color=ACCENT, lw=2.2, zorder=5, label="_nolegend_")

    # annotate β and p
    coef  = d["model"].params.get("attractiveness_score", np.nan)
    pval  = d["model"].pvalues.get("attractiveness_score", np.nan)
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else "n.s."
    prefix = "ln" if d["log"] else ""
    ax.text(0.97, 0.05,
            f"β = {coef:.3f}{stars}\np = {pval:.3f}\nR² = {d['model'].rsquared:.3f}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111111", alpha=0.85))

    ax.set_xlabel("Attractiveness (residualised)", fontsize=10, labelpad=6)
    y_label = f"{prefix}({d['label']}) residualised" if d["log"] else f"{d['label']} residualised"
    ax.set_ylabel(y_label, fontsize=10, labelpad=6)
    ax.set_title(d["label"], fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(labelsize=9)

    if col_idx == 0:
        legend = ax.legend(
            title="Party", title_fontsize=9, fontsize=9,
            loc="upper left",
            markerscale=1.3
        )
        legend.get_title().set_color(FG)

# ── Coefficient comparison (bottom panel) ────────────────────────────────────
ax_coef = fig.add_subplot(gs[1, :])

labels, coefs, errs, pvals = [], [], [], []
for col, d in fitted.items():
    m = d["model"]
    labels.append(d["label"])
    coefs.append(m.params.get("attractiveness_score", np.nan))
    errs.append(m.bse.get("attractiveness_score", np.nan) * 1.96)   # 95% CI
    pvals.append(m.pvalues.get("attractiveness_score", np.nan))

y_pos = np.arange(len(labels))
bar_colors = [
    "#2ECC71" if p < 0.05 else "#E74C3C" if p < 0.1 else "#95A5A6"
    for p in pvals
]

ax_coef.barh(y_pos, coefs, xerr=errs, color=bar_colors,
             height=0.45, capsize=6, error_kw=dict(ecolor=FG, lw=1.5, capthick=1.5),
             zorder=3)
ax_coef.axvline(0, color=FG, lw=1.2, ls="--", alpha=0.6, zorder=4)
ax_coef.set_yticks(y_pos)
ax_coef.set_yticklabels(
    [f"{l}\n(β={c:.3f}, p={p:.3f})" for l, c, p in zip(labels, coefs, pvals)],
    fontsize=10
)
ax_coef.set_xlabel("Attractiveness coefficient  (±95% CI)", fontsize=11, labelpad=8)
ax_coef.set_title("Attractiveness Effect Across Models  [green = p<0.05, orange = p<0.1, grey = n.s.]",
                  fontsize=11, fontweight="bold", pad=10)
ax_coef.tick_params(axis="x", labelsize=9)

plt.savefig("regression_plot.png", dpi=160, bbox_inches="tight", facecolor=BG)
print("\nSaved regression_plot.png")

# ── 4. Markdown table ─────────────────────────────────────────────────────────
def fmt_coef(val, pval, scale=1, log=False):
    stars = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
    if log:
        # coefficient is in log units; convert to % change
        pct = (np.exp(val) - 1) * 100
        return f"{pct:+.1f}%{stars}"
    return f"{val / scale:+.3f}{stars}"

def fmt_se(val, scale=1, log=False):
    if log:
        return f"({val:.3f} log)"
    return f"({val / scale:.3f})"

def fmt_p(p):
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"

rows = []
row_names = [
    ("attractiveness_score",                            "**Attractiveness (0–10)**"),
    ("C(party, Treatment('Democrat'))[T.Republican]",   "**Party (Republican)**"),
    ("C(gender, Treatment('Male'))[T.Female]",          "**Gender (Female)**"),
    ("fec_cycle",                                       "**FEC Cycle**"),
]

for param_key, row_label in row_names:
    row = [row_label]
    for col, d in fitted.items():
        m = d["model"]
        if param_key in m.params:
            c = m.params[param_key]
            se = m.bse[param_key]
            p  = m.pvalues[param_key]
            row.append(fmt_coef(c, p, d["scale"], d["log"]))
        else:
            row.append("—")
    rows.append(row)

    # SE row
    se_row = [""]
    for col, d in fitted.items():
        m = d["model"]
        if param_key in m.bse:
            se_row.append(fmt_se(m.bse[param_key], d["scale"], d["log"]))
        else:
            se_row.append("")
    rows.append(se_row)

# Spacer + stats
rows.append(["---"] * (len(OUTCOMES) + 1))
r2_row = ["**R²**"]
n_row  = ["**N**"]
for col, d in fitted.items():
    r2_row.append(f"{d['model'].rsquared:.3f}")
    n_row.append(str(d["n"]))
rows += [r2_row, n_row]

# header
col_headers = [""] + [f"**{d['label']} ({d['unit']})**" for d in fitted.values()]
header = "| " + " | ".join(col_headers) + " |"
sep    = "| " + " | ".join(["---"] * len(col_headers)) + " |"
body   = "\n".join("| " + " | ".join(r) + " |" for r in rows)

note = (
    "\n*Coefficients for log-transformed outcomes (Total Funding, Indiv. Itemized) "
    "expressed as % change per unit increase in attractiveness. "
    "Standard errors in parentheses. Stars: \\*p<0.05, \\*\\*p<0.01, \\*\\*\\*p<0.001.*"
)

md = f"## Regression Results\n\n{header}\n{sep}\n{body}\n{note}\n"

with open("regression_results.md", "w") as f:
    f.write(md)

print("\n" + md)
print("Saved regression_results.md")
