"""
get_margins.py
Compute win_margin_pct for every member in scores2.csv.
  - House  : MIT Election Lab 1976-2024-house.tab (local file)
  - Senate : Wikipedia per-race pages (scraped for 2020, 2022, 2024)

Outputs: margins.csv  with columns  frame, win_margin_pct
"""

import time, re
import pandas as pd
import requests
from difflib import get_close_matches

# ── 1. Load scores and extract clean names ────────────────────────────────────
df = pd.read_csv("scores2.csv", header=None, names=["frame", "score"])
df = df[~df["score"].isin(["attractiveness_score", "error", "no_face", "crop_error"])]
df["name"] = df["frame"].str.replace(".jpg", "", regex=False).str.replace("_", " ").str.strip()

# ── 2. House margins from MIT tab file ────────────────────────────────────────
print("Loading MIT house tab file...")
house = pd.read_csv("1976-2024-house.tab", sep=None, engine="python")
house.columns = [c.lower().strip() for c in house.columns]

# filter to 2024 general, non-writein
house = house[
    (house["year"] == 2024) &
    (house["stage"].str.upper() == "GEN") &
    (house["writein"].astype(str).str.upper() != "TRUE")
]
house["candidatevotes"] = pd.to_numeric(house["candidatevotes"], errors="coerce")
house = house.dropna(subset=["candidatevotes"])
print(f"  {len(house)} 2024 general house rows")

# sum across voting modes (mail-in, election day, etc.) per candidate per district
house_agg = (
    house.groupby(["state_po", "district", "candidate"], as_index=False)
    ["candidatevotes"].sum()
)

house_margins = {}  # "FIRST LAST" -> margin_pct
for _, race in house_agg.groupby(["state_po", "district"]):
    race = race.sort_values("candidatevotes", ascending=False)
    total = race["candidatevotes"].sum()
    if total == 0:
        continue
    winner_pct = race.iloc[0]["candidatevotes"] / total * 100
    runner_pct = (race.iloc[1]["candidatevotes"] / total * 100) if len(race) > 1 else 0
    margin = round(winner_pct - runner_pct, 2)
    house_margins[str(race.iloc[0]["candidate"]).upper().strip()] = margin

print(f"  House margin map: {len(house_margins)} winners")

# ── 3. Senate margins from Wikipedia ──────────────────────────────────────────
# Determine each senator's most recent election year from congress-legislators
import yaml
print("Fetching congress-legislators for senate class data...")
leg_yaml = requests.get(
    "https://raw.githubusercontent.com/unitedstates/congress-legislators/main/legislators-current.yaml",
    timeout=30
).text
legislators = yaml.safe_load(leg_yaml)

# map "FIRST LAST" -> election_year  for senators only
senator_years = {}
for leg in legislators:
    if leg["terms"][-1].get("type") != "sen":
        continue
    start_year = int(str(leg["terms"][-1].get("start", "2001"))[:4])
    election_year = start_year - 1   # term starts Jan 3 of odd year after election
    first = leg["name"].get("first", "")
    last  = leg["name"]["last"]
    key   = f"{first.upper()} {last.upper()}".strip()
    senator_years[key] = election_year

needed_years = sorted(set(senator_years.values()))
print(f"  Senate election years needed: {needed_years}")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

def fetch_senate_race(state, year):
    """
    Fetch a single state's senate election page from Wikipedia.
    Returns (winner_name_upper, margin_pct) or (None, None).
    """
    import io
    state_clean = state.replace(" ", "_")
    url = f"https://en.wikipedia.org/wiki/{year}_United_States_Senate_election_in_{state_clean}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return None, None
        tables = pd.read_html(io.StringIO(resp.text))
    except Exception:
        return None, None

    for t in tables:
        t.columns = [str(c).lower() for c in t.columns]
        # find a table with vote counts
        vote_col = next((c for c in t.columns if c == "votes" or "votes" in c.split()), None)
        name_col = next((c for c in t.columns if "candidate" in c or "nominee" in c), None)
        if not vote_col or not name_col:
            continue
        t[vote_col] = pd.to_numeric(
            t[vote_col].astype(str).str.replace(",", "").str.replace(" ", ""), errors="coerce"
        )
        t = t.dropna(subset=[vote_col])
        t = t[t[vote_col] > 0].sort_values(vote_col, ascending=False)
        if len(t) == 0:
            continue
        total = t[vote_col].sum()
        winner_pct = t.iloc[0][vote_col] / total * 100
        runner_pct = (t.iloc[1][vote_col] / total * 100) if len(t) > 1 else 0
        margin = round(winner_pct - runner_pct, 2)
        winner_raw = str(t.iloc[0][name_col]).strip()
        # strip party suffix like "(R)" or "[1]"
        winner_clean = re.sub(r"[\(\[].*", "", winner_raw).strip().upper()
        return winner_clean, margin

    return None, None

# get all states from the house tab (covers territories too)
all_states = sorted(house["state_po"].dropna().unique())

senate_margins = {}   # "FIRST LAST" -> margin_pct
for year in needed_years:
    print(f"  Scraping Wikipedia for {year} senate races...")
    # get list of states with senate races that year from the legislators data
    states_this_year = set()
    for leg in legislators:
        if leg["terms"][-1].get("type") != "sen":
            continue
        start_year = int(str(leg["terms"][-1].get("start", "2001"))[:4])
        if start_year - 1 == year:
            states_this_year.add(leg["terms"][-1].get("state", ""))

    # Also need the full state name for Wikipedia URL — build from YAML
    state_abbr_to_name = {}
    for leg in legislators:
        t = leg["terms"][-1]
        abbr = t.get("state", "")
        # use the state field from the house tab to get full names
        matching = house[house["state_po"] == abbr]["state"].unique()
        if len(matching) > 0:
            state_abbr_to_name[abbr] = matching[0].title()

    scraped = 0
    for abbr in sorted(states_this_year):
        state_name = state_abbr_to_name.get(abbr)
        if not state_name:
            continue
        winner, margin = fetch_senate_race(state_name, year)
        if winner and margin is not None:
            senate_margins[winner] = margin
            scraped += 1
        time.sleep(0.4)

    print(f"    Got {scraped} senate margins for {year}")

print(f"  Senate margin map: {len(senate_margins)} winners")

# ── 4. Match CSV names to margins ─────────────────────────────────────────────
all_margins = {**house_margins, **senate_margins}   # "FIRST LAST" -> pct
all_keys    = list(all_margins.keys())

def get_margin(csv_name):
    key = csv_name.upper().strip()
    # direct
    if key in all_margins:
        return all_margins[key]
    # fuzzy
    close = get_close_matches(key, all_keys, n=1, cutoff=0.72)
    if close:
        return all_margins[close[0]]
    # last-name only (works for unique last names)
    last = key.split()[-1]
    hits = {k: v for k, v in all_margins.items() if k.split()[-1] == last}
    if len(hits) == 1:
        return next(iter(hits.values()))
    return None

df["win_margin_pct"] = df["name"].apply(get_margin)

# ── 5. Save ───────────────────────────────────────────────────────────────────
df[["frame", "win_margin_pct"]].to_csv("margins.csv", index=False)
covered = df["win_margin_pct"].notna().sum()
print(f"\nDone. {covered}/{len(df)} margins filled.")
print(f"Saved margins.csv")
print(df[df["win_margin_pct"].notna()].head(10)[["frame","win_margin_pct"]].to_string())
