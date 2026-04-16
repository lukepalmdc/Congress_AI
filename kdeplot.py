import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import gender_guesser.detector as gender
import re

# ── Style ─────────────────────────────────────────────────────────────────────
DEM_COLOR = "#2E74C0"
REP_COLOR = "#C0392B"
BG = "#0B0F14"
FG = "#EAEAEA"
GRID = "#2A2F36"

sns.set_theme(style="dark")

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "axes.titlecolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "grid.color": GRID,
    "text.color": FG,
    "font.size": 12
})

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("scores_enriched.csv")

df = df[df["party"].isin(["Democrat", "Republican"])]
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce")
df["attractiveness_score"] = df["attractiveness_score"] * 2
df = df.dropna(subset=["attractiveness_score"])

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

print(df["gender"].value_counts())

# ── 2. MAIN KDE (original) ─────────────────────────────────────────────────────
plt.figure(figsize=(12, 6))

sns.kdeplot(
    data=df[df["party"] == "Democrat"],
    x="attractiveness_score",
    fill=True,
    alpha=0.4,
    linewidth=2.5,
    color=DEM_COLOR,
    label="Democrats"
)

sns.kdeplot(
    data=df[df["party"] == "Republican"],
    x="attractiveness_score",
    fill=True,
    alpha=0.4,
    linewidth=2.5,
    color=REP_COLOR,
    label="Republicans"
)

# Means
dem_mean = df[df["party"] == "Democrat"]["attractiveness_score"].mean()
rep_mean = df[df["party"] == "Republican"]["attractiveness_score"].mean()

plt.axvline(dem_mean, color=DEM_COLOR, linestyle="--", linewidth=2)
plt.axvline(rep_mean, color=REP_COLOR, linestyle="--", linewidth=2)

plt.title(
    "Candidate Attractiveness Distribution by Party\nWho Wins the Beauty Primary?",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Attractiveness Score")
plt.ylabel("Density")

plt.legend()
plt.tight_layout()
plt.savefig("kde_party.png", dpi=160, facecolor=BG)
plt.show()

# ── 3. FACET BY GENDER ────────────────────────────────────────────────────────
g = sns.FacetGrid(
    df,
    col="gender",
    height=5,
    aspect=1.2
)

g.map_dataframe(
    sns.kdeplot,
    x="attractiveness_score",
    hue="party",
    fill=True,
    alpha=0.4,
    linewidth=2,
    palette={"Democrat": DEM_COLOR, "Republican": REP_COLOR},
    common_norm=False
)

g.add_legend()

g.fig.subplots_adjust(top=0.85)

g.fig.suptitle(
    "Attractiveness Distribution by Party and Gender",
    fontsize=15,
    fontweight="bold"
)

plt.savefig("kde_by_gender.png", dpi=160, facecolor=BG)
plt.show()