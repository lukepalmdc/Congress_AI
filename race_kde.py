"""
race_kde.py
1. Adds is_black column to scores_enriched.csv (Congressional Black Caucus members)
2. Plots a stylish KDE of attractiveness scores broken down by race and party
"""

import warnings
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from difflib import get_close_matches
import gender_guesser.detector as gender

# ── Style ─────────────────────────────────────────────────────────────────────
BG    = "#0F0F0F"
FG    = "#E8E8E8"
GRID  = "#2A2A2A"
ACCENT = "#F5A623"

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

# ── CBC member list (119th Congress) ──────────────────────────────────────────
CBC_MEMBERS = {
    # Senate
    "Cory Booker", "Raphael Warnock", "Angela Alsobrooks", "Lisa Blunt Rochester",
    # House
    "Shomari Figures", "Terri Sewell", "Lateefah Simon", "Sydney Kamlager-Dove",
    "Maxine Waters", "Joe Neguse", "Jahana Hayes", "Eleanor Holmes Norton",
    "Maxwell Frost", "Sheila Cherfilus-McCormick", "Frederica Wilson",
    "Sanford Bishop", "Hank Johnson", "Nikema Williams", "Lucy McBath",
    "David Scott", "Jonathan Jackson", "Robin Kelly", "Danny Davis",
    "Lauren Underwood", "Andre Carson", "Troy Carter", "Cleo Fields",
    "Glenn Ivey", "Kweisi Mfume", "Ayanna Pressley", "Ilhan Omar",
    "Bennie Thompson", "Wesley Bell", "Emanuel Cleaver", "Steven Horsford",
    "Herb Conaway", "LaMonica McIver", "Bonnie Watson Coleman", "Gregory Meeks",
    "Hakeem Jeffries", "Yvette Clarke", "Ritchie Torres", "Don Davis",
    "Valerie Foushee", "Alma Adams", "Joyce Beatty", "Shontel Brown",
    "Emilia Sykes", "Janelle Bynum", "Dwight Evans", "Summer Lee",
    "Gabe Amo", "Jim Clyburn", "Al Green", "Christian Menefee",
    "Jasmine Crockett", "Marc Veasey", "Bobby Scott", "Jennifer McClellan",
    "Marilyn Strickland", "Gwen Moore", "Stacey Plaskett",
    # common name variants in the dataset
    "Henry Johnson", "Robert Scott", "Donald Davis", "James Clyburn",
}

CBC_LOWER = {n.lower() for n in CBC_MEMBERS}

# ── Load & tag ────────────────────────────────────────────────────────────────
df = pd.read_csv("scores_enriched.csv")
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce")
df["name"] = df["frame"].str.replace(".jpg", "", regex=False).str.replace("_", " ")

all_cbc_lower = list(CBC_LOWER)

def is_black(name):
    key = name.strip().lower()
    if key in CBC_LOWER:
        return True
    close = get_close_matches(key, all_cbc_lower, n=1, cutoff=0.82)
    return bool(close)

df["is_black"] = df["name"].apply(is_black)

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

df["gender"] = df["name"].apply(infer_gender)

df.to_csv("scores_enriched.csv", index=False)

black_n = df["is_black"].sum()
print(f"Tagged {black_n} Black members of Congress")
print(df[df["is_black"]][["name", "attractiveness_score"]].to_string())

# ── KDE plot ──────────────────────────────────────────────────────────────────
plot_df = df.dropna(subset=["attractiveness_score", "party"])
plot_df = plot_df[plot_df["party"].isin(["Democrat", "Republican"])]

fig, axes = plt.subplots(1, 3, figsize=(22, 6), facecolor=BG)
fig.suptitle("Attractiveness Score Distribution by Race & Party",
             fontsize=15, fontweight="bold", color=FG, y=1.02)

# ── Left: Black vs non-Black ──────────────────────────────────────────────────
ax = axes[0]
ax.set_facecolor("#1A1A1A")

groups = {
    "Black members":     (plot_df[plot_df["is_black"]],     "#F5A623", 2.5),
    "Non-Black members": (plot_df[~plot_df["is_black"]],    "#7B68EE", 1.5),
}
means_left = []
for label, (sub, color, lw) in groups.items():
    if len(sub) < 5:
        continue
    sns.kdeplot(
        data=sub, x="attractiveness_score",
        color=color, lw=lw, fill=True, alpha=0.18, ax=ax, label=label
    )
    sns.kdeplot(
        data=sub, x="attractiveness_score",
        color=color, lw=lw, fill=False, ax=ax
    )
    means_left.append((sub["attractiveness_score"].mean(), color))

for mean, color in means_left:
    ax.axvline(mean, color=color, lw=1.2, ls="--", alpha=0.85)
    ax.text(mean + 0.02, ax.get_ylim()[1] * 0.02,
            f"μ={mean:.2f}", color=color, fontsize=9, va="bottom")

ax.set_xlabel("Attractiveness Score (0–10)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("Black vs. Non-Black Members", fontsize=12, fontweight="bold")
leg = ax.legend(fontsize=10)
for t in leg.get_texts(): t.set_color(FG)

# ── Right: 4-way breakdown (Black Dem, Black Rep, Non-Black Dem, Non-Black Rep)
ax = axes[1]
ax.set_facecolor("#1A1A1A")

combos = [
    ("Black Democrat",     plot_df[plot_df["is_black"]  & (plot_df["party"] == "Democrat")],  "#F5A623", "-",  2.2),
    ("Black Republican",   plot_df[plot_df["is_black"]  & (plot_df["party"] == "Republican")], "#E05252", "-",  2.2),
    ("White Democrat",     plot_df[~plot_df["is_black"] & (plot_df["party"] == "Democrat")],  "#4A90D9", "--", 1.5),
    ("White Republican",   plot_df[~plot_df["is_black"] & (plot_df["party"] == "Republican")], "#C0392B", "--", 1.5),
]
means_right = []
for label, sub, color, ls, lw in combos:
    if len(sub) < 5:
        print(f"  Skipping {label} (N={len(sub)})")
        continue
    sns.kdeplot(
        data=sub, x="attractiveness_score",
        color=color, lw=lw, ls=ls, fill=True, alpha=0.12, ax=ax, label=f"{label} (N={len(sub)})"
    )
    sns.kdeplot(
        data=sub, x="attractiveness_score",
        color=color, lw=lw, ls=ls, fill=False, ax=ax
    )
    means_right.append((sub["attractiveness_score"].mean(), color))

# draw vlines + labels after all KDEs so ylim is finalised
for mean, color in means_right:
    ax.axvline(mean, color=color, lw=1.2, ls=":", alpha=0.85)
    ax.text(mean + 0.02, ax.get_ylim()[1] * 0.02,
            f"μ={mean:.2f}", color=color, fontsize=8.5, va="bottom")

ax.set_xlabel("Attractiveness Score (0–10)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("By Race × Party", fontsize=12, fontweight="bold")
leg = ax.legend(fontsize=9)
for t in leg.get_texts(): t.set_color(FG)

# ── Right: by gender ──────────────────────────────────────────────────────────
ax = axes[2]
ax.set_facecolor("#1A1A1A")

gender_df = df[df["gender"].isin(["Male", "Female"])].dropna(subset=["attractiveness_score", "party"])
gender_combos = [
    ("Male",   gender_df[gender_df["gender"] == "Male"],   "#4A90D9", "-",  2.0),
    ("Female", gender_df[gender_df["gender"] == "Female"], "#E056A0", "--", 2.0),
]

means_gender = []
for label, sub, color, ls, lw in gender_combos:
    if len(sub) < 5:
        continue
    sns.kdeplot(data=sub, x="attractiveness_score",
                color=color, lw=lw, ls=ls, fill=True, alpha=0.18,
                ax=ax, label=f"{label} (N={len(sub)})")
    sns.kdeplot(data=sub, x="attractiveness_score",
                color=color, lw=lw, ls=ls, fill=False, ax=ax)
    means_gender.append((sub["attractiveness_score"].mean(), color))

for mean, color in means_gender:
    ax.axvline(mean, color=color, lw=1.2, ls="--", alpha=0.85)
    ax.text(mean + 0.02, ax.get_ylim()[1] * 0.02,
            f"μ={mean:.2f}", color=color, fontsize=9, va="bottom")

ax.set_xlabel("Attractiveness Score (0–10)", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("By Gender", fontsize=12, fontweight="bold")
leg = ax.legend(fontsize=10)
for t in leg.get_texts(): t.set_color(FG)

plt.tight_layout()
plt.savefig("race_kde.png", dpi=160, bbox_inches="tight", facecolor=BG)
print("\nSaved race_kde.png")
plt.show()
