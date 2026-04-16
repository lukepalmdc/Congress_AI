"""
top10_chart.py
Beautiful chart of the top 10 congress members by attractiveness score,
with their portrait photos, on a dark stylish background.
"""

import argparse, numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image, ImageDraw, ImageOps
import os, warnings
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument("--top",    action="store_true", help="Show 10 highest scores")
parser.add_argument("--bottom", action="store_true", help="Show 10 lowest scores")
args = parser.parse_args()
if args.top:
    MODE = "top"
elif args.bottom:
    MODE = "bottom"
else:
    MODE = "default"   # ranks 11–20 from bottom

# ── Config ────────────────────────────────────────────────────────────────────
FACES_DIR  = r"FPEM/congress_faces"
SCORES_CSV = "scores2.csv"
BG         = "#0A0A0F"
PANEL_BG   = "#12121A"
FG         = "#F0F0F0"
GOLD       = "#F5C518"
SILVER     = "#B0B8C1"
BRONZE     = "#CD7F32"
ACCENT     = "#7B68EE"
GRID       = "#1E1E2E"

PARTY_COLORS = {"Democrat": "#4A90D9", "Republican": "#E05252", None: "#888888"}

# ── Load scores ───────────────────────────────────────────────────────────────
df = pd.read_csv(SCORES_CSV, header=None, names=["frame", "score"])
df = df[~df["score"].isin(["attractiveness_score", "error", "no_face", "crop_error"])]
df["score"] = pd.to_numeric(df["score"], errors="coerce") * 2
df = df.dropna(subset=["score"])
df["name"] = df["frame"].str.replace(".jpg", "", regex=False).str.replace("_", " ")
# Select members based on mode
#   default  → ranks 11–20 from the bottom (2nd-worst decile)
#   --bottom → ranks  1–10 from the bottom (worst)
#   --top    → ranks  1–10 from the top    (best)
df_sorted_asc  = df.sort_values("score", ascending=True).reset_index(drop=True)
df_sorted_desc = df.sort_values("score", ascending=False).reset_index(drop=True)

if MODE == "top":
    top10       = df_sorted_desc.iloc[:10].reset_index(drop=True)
    rank_offset = 1          # display rank 1..10
elif MODE == "bottom":
    top10       = df_sorted_asc.iloc[:10].reset_index(drop=True)
    rank_offset = 1
else:  # default: bottom 20–11
    top10       = df_sorted_asc.iloc[10:20].reset_index(drop=True)
    rank_offset = 11         # display rank 11..20

# Try to pull party from enriched CSV
try:
    enriched = pd.read_csv("scores_enriched.csv")[["frame", "party"]]
    top10 = top10.merge(enriched, on="frame", how="left")
except Exception:
    top10["party"] = None

print(f"Mode: {MODE}  |  showing ranks {rank_offset}–{rank_offset+9}")
print(top10[["name", "score", "party"]].to_string())

# ── Image helpers ─────────────────────────────────────────────────────────────
def load_circular_portrait(path, size=220):
    """Load image, crop to square, apply circular mask, add thin ring."""
    img = Image.open(path).convert("RGBA")
    # centre-crop to square
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    img = img.resize((size, size), Image.LANCZOS)

    # circular mask
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, size - 1, size - 1), fill=255)
    img.putalpha(mask)

    # composite onto transparent background
    result = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    result.paste(img, mask=img)
    return np.array(result) / 255.0

def rank_color(rank):
    if rank == 0:   return GOLD
    if rank == 1:   return SILVER
    if rank == 2:   return BRONZE
    return ACCENT

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 13), facecolor=BG)

# Title
fig.text(0.5, 0.96,
         {"top": "Most Attractive Members of Congress",
          "bottom": "Least Attractive Members of Congress",
          "default": "2nd-Worst Decile: Ranks 11–20 in Attractiveness"}[MODE if MODE in ("top","bottom") else "default"],
         ha="center", va="top", fontsize=26, fontweight="bold",
         color=FG, fontfamily="sans-serif")
fig.text(0.5, 0.925,
         f"Attractiveness scored 0–10 by FPEM  ·  Ranks {rank_offset}–{rank_offset + 9}",
         ha="center", va="top", fontsize=12, color="#888899")

# Grid: 2 rows × 5 cols for portraits + bars below each
gs = gridspec.GridSpec(
    2, 5,
    figure=fig,
    hspace=0.05, wspace=0.06,
    top=0.88, bottom=0.04,
    left=0.03, right=0.97
)

for rank, row in top10.iterrows():
    col_idx = rank % 5
    row_idx = rank // 5

    ax = fig.add_subplot(gs[row_idx, col_idx])
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ── panel background with rounded border ─────────────────────────────────
    ring_col = rank_color(rank)
    fancy = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.02",
        linewidth=2.5 if rank < 3 else 1.2,
        edgecolor=ring_col,
        facecolor=PANEL_BG,
        transform=ax.transAxes, clip_on=False
    )
    ax.add_patch(fancy)

    # ── portrait ─────────────────────────────────────────────────────────────
    img_path = os.path.join(FACES_DIR, row["frame"])
    if os.path.exists(img_path):
        try:
            portrait = load_circular_portrait(img_path, size=240)
            im = OffsetImage(portrait, zoom=0.44)
            ab = AnnotationBbox(im, (0.5, 0.62),
                                frameon=False, xycoords="axes fraction")
            ax.add_artist(ab)
        except Exception as e:
            ax.text(0.5, 0.62, "📷", ha="center", va="center",
                    fontsize=32, transform=ax.transAxes)
    else:
        ax.text(0.5, 0.62, "?", ha="center", va="center",
                fontsize=32, color="#555", transform=ax.transAxes)

    # ── rank badge ────────────────────────────────────────────────────────────
    internal_rank = rank_offset + rank   # 1-based rank within sorted order
    # rank 1 = most attractive, rank 538 = least attractive
    if MODE == "top":
        display_rank = internal_rank           # best → #1/538
    else:
        display_rank = 539 - internal_rank     # worst → #538/538, 11th worst → #528/538

    medal = {1: "🥇", 2: "🥈", 3: "🥉"} if MODE == "top" else \
            {538: "🥇", 537: "🥈", 536: "🥉"} if MODE == "bottom" else {}
    if display_rank in medal:
        ax.text(0.13, 0.89, medal[display_rank],
                ha="center", va="center", fontsize=18,
                transform=ax.transAxes)
    ax.text(0.5, 0.895, f"#{display_rank}/538",
            ha="center", va="center", fontsize=9,
            fontweight="bold", color=ring_col,
            transform=ax.transAxes)

    # ── name ─────────────────────────────────────────────────────────────────
    name = row["name"]
    # wrap long names
    parts = name.split()
    if len(parts) > 2:
        name_display = " ".join(parts[:2]) + "\n" + " ".join(parts[2:])
    else:
        name_display = name
    ax.text(0.5, 0.285, name_display,
            ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=FG,
            transform=ax.transAxes, linespacing=1.35)

    # ── party pill ───────────────────────────────────────────────────────────
    party = row.get("party", None)
    party_color = PARTY_COLORS.get(party, PARTY_COLORS[None])
    party_label = "D" if party == "Democrat" else "R" if party == "Republican" else "?"
    pill = FancyBboxPatch(
        (0.32, 0.155), 0.36, 0.075,
        boxstyle="round,pad=0.01",
        linewidth=0, facecolor=party_color + "55",
        edgecolor=party_color,
        transform=ax.transAxes
    )
    ax.add_patch(pill)
    ax.text(0.5, 0.193, party_label,
            ha="center", va="center", fontsize=9,
            fontweight="bold", color=party_color,
            transform=ax.transAxes)

    # ── score bar ─────────────────────────────────────────────────────────────
    score = row["score"]
    bar_w = 0.78
    bar_x = 0.11
    bar_y = 0.075
    bar_h = 0.052

    # background track
    track = FancyBboxPatch(
        (bar_x, bar_y), bar_w, bar_h,
        boxstyle="round,pad=0.005",
        linewidth=0, facecolor="#1E1E2E",
        transform=ax.transAxes
    )
    ax.add_patch(track)

    # filled portion
    fill_w = bar_w * (score / 10)
    fill = FancyBboxPatch(
        (bar_x, bar_y), fill_w, bar_h,
        boxstyle="round,pad=0.005",
        linewidth=0, facecolor=ring_col,
        transform=ax.transAxes
    )
    ax.add_patch(fill)

    # score text
    ax.text(bar_x + bar_w + 0.02, bar_y + bar_h / 2,
            f"{score:.1f}",
            ha="left", va="center", fontsize=10,
            fontweight="bold", color=ring_col,
            transform=ax.transAxes)

# ── footer ────────────────────────────────────────────────────────────────────
fig.text(0.5, 0.005,
         "Scores from FPEM (Face Prior Enhanced Model, ICCV 2025)  ·  "
         "Party: D = Democrat  R = Republican",
         ha="center", fontsize=9, color="#555566")

out_file = {"top": "top10_attractiveness.png",
            "bottom": "bottom10_attractiveness.png"}.get(MODE, "bottom20to11_attractiveness.png")
plt.savefig(out_file, dpi=160, bbox_inches="tight", facecolor=BG)
print(f"\nSaved {out_file}")
plt.show()
