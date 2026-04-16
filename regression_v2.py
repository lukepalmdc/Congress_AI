import warnings
warnings.filterwarnings("ignore")
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
import gender_guesser.detector as gender
# ── 0. Style ──────────────────────────────────────────────────────────────────
PARTY_COLORS = {
    "Democrat": "#3A7EBF",
    "Republican": "#C0392B",
    "Independent": "#8E44AD"
}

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
df["fec_cycle"] = pd.to_numeric(df["fec_cycle"], errors="coerce")
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce")
df["attractiveness_score"] = df["attractiveness_score"] * 2
df = df.dropna(subset=["attractiveness_score", "party", "fec_cycle"])

print(f"N after cleaning: {len(df)}")


# ── 1. Infer gender from name ─────────────────────────────────────────────────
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
    else:
        return "Unknown"

# assumes column like "candidate_name" or similar — adjust if needed
name_col = "name"  # 🔴 CHANGE if your column differs

df['name'] = df['frame'].str.replace('_', ' ')

df['name'] = df['name'].str.replace('.jpg', '')

df["gender"] = df[name_col].apply(infer_gender)

# Optional: drop unknowns for cleaner plots
df = df[df["gender"].isin(["Male", "Female"])]



# ── 2. Outcomes ───────────────────────────────────────────────────────────────
OUTCOMES = {
    "win_margin_pct": ("Win Margin", "%", 1, False),
    "total_funding": ("Total Funding", "$M", 1e6, True),
    "individual_itemized": ("Indiv. Itemized", "$M", 1e6, True),
}

# ── 3. Fit models by FEC cycle ────────────────────────────────────────────────
cycle_results = {}
partial_data = {}

for col, (label, unit, scale, log_flag) in OUTCOMES.items():

    sub = df.dropna(subset=[col]).copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub.dropna(subset=[col])

    if log_flag:
        sub = sub[sub[col] > 0]
        sub["_y"] = np.log(sub[col])
    else:
        sub["_y"] = sub[col]

    results = []
    partial_rows = []

    for cycle, grp in sub.groupby("fec_cycle"):

        if len(grp) < 20:
            continue

        # ── Model ─────────────────────────────────────────────────────────────
        model = smf.ols(
            "_y ~ attractiveness_score + C(party, Treatment('Democrat')) + gender",
            data=grp
        ).fit()

        coef = model.params.get("attractiveness_score", np.nan)
        se   = model.bse.get("attractiveness_score", np.nan)
        pval = model.pvalues.get("attractiveness_score", np.nan)

        results.append({
            "fec_cycle": cycle,
            "coef": coef,
            "ci_low": coef - 1.96 * se,
            "ci_high": coef + 1.96 * se,
            "pval": pval,
            "n": len(grp)
        })

        # ── Partial regression (within cycle) ─────────────────────────────────
        resid_y = smf.ols(
            "_y ~ C(party, Treatment('Democrat')) + gender",
            data=grp
        ).fit().resid

        resid_x = smf.ols(
            "attractiveness_score ~ C(party, Treatment('Democrat')) + gender",
            data=grp
        ).fit().resid


        temp = grp.copy()
        temp["resid_x"] = resid_x
        temp["resid_y"] = resid_y
        temp["fec_cycle"] = cycle
        partial_rows.append(temp)

    cycle_results[col] = pd.DataFrame(results).sort_values("fec_cycle")
    partial_data[col] = pd.concat(partial_rows)

# ── 4. Plot 1: Coefficient trends ─────────────────────────────────────────────
fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(18, 5), facecolor=BG)

if len(OUTCOMES) == 1:
    axes = [axes]

for ax, (col, df_cycle) in zip(axes, cycle_results.items()):
    label = OUTCOMES[col][0]

    ax.plot(df_cycle["fec_cycle"], df_cycle["coef"], marker="o", color=ACCENT)

    ax.fill_between(
        df_cycle["fec_cycle"],
        df_cycle["ci_low"],
        df_cycle["ci_high"],
        alpha=0.2,
        color=ACCENT
    )

    for _, row in df_cycle.iterrows():
        color = "#2ECC71" if row["pval"] < 0.05 else "#E74C3C"
        ax.scatter(row["fec_cycle"], row["coef"], color=color, s=40, zorder=5)

    ax.axhline(0, linestyle="--", color=FG, alpha=0.6)
    ax.set_title(label, fontsize=12, fontweight="bold")
    ax.set_xlabel("FEC Cycle")
    ax.set_ylabel("Attractiveness Coefficient")

plt.suptitle(
    "Effect of Attractiveness by FEC Cycle",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout()
plt.savefig("coef_by_cycle.png", dpi=160, facecolor=BG)
print("Saved coef_by_cycle.png")

# ── 5. Plot 2: Partial regression faceted by cycle ────────────────────────────
for col, df_part in partial_data.items():

    label = OUTCOMES[col][0]

    g = sns.FacetGrid(
        df_part,
        col="fec_cycle",
        col_wrap=4,
        height=3.2,
        sharex=False,
        sharey=False
    )

    def scatter_with_line(data, **kwargs):
        ax = plt.gca()

        for party, grp in data.groupby("party"):
            ax.scatter(
                grp["resid_x"],
                grp["resid_y"],
                color=PARTY_COLORS.get(party, FG),
                alpha=0.6,
                s=18
            )

        if len(data) > 5:
            slope, intercept, *_ = stats.linregress(data["resid_x"], data["resid_y"])
            x = np.linspace(data["resid_x"].min(), data["resid_x"].max(), 100)
            ax.plot(x, intercept + slope * x, color=ACCENT, lw=1.5)

    g.map_dataframe(scatter_with_line)

    g.set_axis_labels("Attractiveness (residual)", f"{label} (residual)")
    g.fig.subplots_adjust(top=0.9)

    g.fig.suptitle(f"Partial Regression by FEC Cycle — {label}", fontsize=14)

    plt.savefig(f"partial_by_cycle_{col}.png", dpi=160, facecolor=BG)
    print(f"Saved partial_by_cycle_{col}.png")

plt.show()