"""
enrich_scores.py
Adds party, win_margin_pct, total_funding, individual_contributions to scores2.csv
Sources:
  - Party + FEC IDs : unitedstates/congress-legislators YAML (GitHub)
  - Funding         : FEC API  (DEMO_KEY, ~6 bulk pages)
  - Win margin      : MIT Election Lab 2024 House/Senate results
"""

import re, time, requests, yaml, io
import pandas as pd
from difflib import get_close_matches

# ── 1. Load scores ────────────────────────────────────────────────────────────
df = pd.read_csv("scores2.csv", header=None, names=["frame", "attractiveness_score"])
# drop duplicate header row and error rows
df = df[df["attractiveness_score"] != "attractiveness_score"]
df = df[~df["attractiveness_score"].isin(["error", "no_face", "crop_error"])]
df["attractiveness_score"] = pd.to_numeric(df["attractiveness_score"], errors="coerce")

def filename_to_name(fname):
    """'Jimmy_Gomez.jpg' -> 'Jimmy Gomez'   |   'J._Correa.jpg' -> 'J. Correa'"""
    name = fname.replace(".jpg", "").replace("_", " ").strip()
    # normalise unicode (accents in some names)
    return name

df["name"] = df["frame"].apply(filename_to_name)

# ── 2. Load congress-legislators YAML ─────────────────────────────────────────
print("Fetching legislators YAML...")
YAML_URL = ("https://raw.githubusercontent.com/unitedstates/"
            "congress-legislators/main/legislators-current.yaml")
leg_raw = requests.get(YAML_URL, timeout=30).text
legislators = yaml.safe_load(leg_raw)

# Build lookup:  "Full Name" -> {party, fec_ids, last, first}
leg_lookup = {}

def add_entry(key, party, fec_ids, first, last, district=""):
    key = key.strip()
    if key:
        leg_lookup[key] = dict(party=party, fec_ids=fec_ids, first=first, last=last, district=district)

for leg in legislators:
    nm   = leg["name"]
    first, last = nm.get("first", ""), nm["last"]
    nick  = nm.get("nickname", "")
    suffix = nm.get("suffix", "")
    term  = leg["terms"][-1]
    party = term.get("party", "")
    ids   = leg["id"].get("fec", [])
    if isinstance(ids, str):
        ids = [ids]

    state    = term.get("state", "")
    district = term.get("district", "")
    ttype    = term.get("type", "")
    if ttype == "rep":
        dist_label = f"{state}-{int(district):02d}" if str(district).isdigit() else state
    else:
        dist_label = f"Sen. {state}"

    add_entry(f"{first} {last}", party, ids, first, last, dist_label)
    if nick:
        add_entry(f"{nick} {last}", party, ids, nick, last, dist_label)
    if first:
        add_entry(f"{first[0]}. {last}", party, ids, first, last, dist_label)

# ── 3. Name matching ───────────────────────────────────────────────────────────
MANUAL_MAP = {
    # abbreviated names in the CSV that need hand-holding
    "J. Correa":   "Lou Correa",
    "C. Franklin": "Chuck Franklin",   # adjust if wrong
    "H. Griffith": "Morgan Griffith",
    "W. Steube":   "Greg Steube",
    "James (Jim) Moylan": "James Moylan",
    "Gilbert Cisneros": "Gil Cisneros",
    "Ernest Gonzales": "Tony Gonzales",  # common alt
    "Aumua Amata Radewagen": "Amata Radewagen",
}

def resolve(name):
    name = MANUAL_MAP.get(name, name)
    if name in leg_lookup:
        return leg_lookup[name]
    close = get_close_matches(name, leg_lookup.keys(), n=1, cutoff=0.72)
    if close:
        return leg_lookup[close[0]]
    # last-name fallback
    last = name.split()[-1]
    for k, v in leg_lookup.items():
        if v["last"].lower() == last.lower():
            return v
    return None

df["_leg"]     = df["name"].apply(resolve)
df["party"]    = df["_leg"].apply(lambda x: x["party"]    if x else None)
df["district"] = df["_leg"].apply(lambda x: x["district"] if x else None)
unmatched = df[df["party"].isna()]["name"].tolist()
if unmatched:
    print(f"  Could not match {len(unmatched)} names: {unmatched[:10]}")

# ── 4. FEC bulk funding fetch ─────────────────────────────────────────────────
print("Fetching FEC candidate totals (bulk)...")
FEC_KEY = "vO1vYxS3b9NdHwHEeKSONASyTYXK4xjeEiM0x4BF"

# Build fec_id -> correct election cycle from legislators YAML
# House: always 2024.  Senate: term start year - 1 (e.g. term starts 2021 → ran in 2020)
fec_id_to_cycle = {}
for leg in legislators:
    term = leg["terms"][-1]
    ids  = leg["id"].get("fec", [])
    if isinstance(ids, str):
        ids = [ids]
    if not ids:
        continue
    if term.get("type") == "rep":
        cycle = 2024
    else:  # senator
        start_year = int(str(term.get("start", "2025"))[:4])
        cycle = start_year - 1
    for fid in ids:
        fec_id_to_cycle[fid] = cycle

all_fec_ids = list(fec_id_to_cycle.keys())
print(f"  Found {len(all_fec_ids)} FEC IDs to look up")

# fetch in batches of 30 IDs
BATCH = 30
fec_totals = {}   # fec_id -> {...fields..., fec_cycle}

for start in range(0, len(all_fec_ids), BATCH):
    batch = all_fec_ids[start:start + BATCH]
    params = [("api_key", FEC_KEY), ("per_page", 100)]
    for fid in batch:
        params.append(("candidate_id", fid))

    try:
        resp = requests.get(
            "https://api.open.fec.gov/v1/candidates/totals/",
            params=params, timeout=20
        )
        data = resp.json()
        for r in data.get("results", []):
            cid        = r.get("candidate_id", "")
            r_cycle    = r.get("cycle", 0)
            want_cycle = fec_id_to_cycle.get(cid, 0)

            # prefer the cycle matching their actual election year;
            # fall back to most recent if exact cycle not found
            already    = fec_totals.get(cid)
            is_exact   = (r_cycle == want_cycle)
            was_exact  = already and (already.get("fec_cycle") == want_cycle)

            if already is None or (is_exact and not was_exact) or \
               (not was_exact and r_cycle > already.get("fec_cycle", 0)):
                fec_totals[cid] = {
                    "total_funding":         r.get("receipts"),
                    "individual_itemized":   r.get("individual_itemized_contributions"),
                    "individual_unitemized": r.get("individual_unitemized_contributions"),
                    "pac_contributions":     r.get("other_political_committee_contributions"),
                    "party_contributions":   r.get("party_and_coordinated_expenditures")
                                             or r.get("party_committee_contributions"),
                    "candidate_self_funding":r.get("candidate_contribution"),
                    "disbursements":         r.get("disbursements"),
                    "fec_cycle":             r_cycle,
                }
        n = len(data.get("results", []))
        print(f"  Batch {start//BATCH + 1}: {n} records  (HTTP {resp.status_code})")
        if n == 0 and resp.status_code != 200:
            print(f"    Response: {resp.text[:300]}")
    except Exception as e:
        print(f"  Batch {start//BATCH + 1} error: {e}")

    time.sleep(2.5)

FEC_FIELDS = [
    "total_funding",
    "individual_itemized",    # donors ≥$200 (named)
    "individual_unitemized",  # small donors <$200
    "pac_contributions",      # PAC / super PAC money
    "party_contributions",    # RNC / DNC etc.
    "candidate_self_funding", # candidate's own money
    "disbursements",          # total spent
    "fec_cycle",              # which election year the data is from
]

def get_fec_data(leg):
    if leg is None:
        return [None] * len(FEC_FIELDS)
    for fid in leg["fec_ids"]:
        if fid in fec_totals:
            d = fec_totals[fid]
            return [d.get(f) for f in FEC_FIELDS]
    return [None] * len(FEC_FIELDS)

fec_rows = df["_leg"].apply(get_fec_data)
for i, col in enumerate(FEC_FIELDS):
    df[col] = fec_rows.apply(lambda x: x[i])

# ── 5. Win margins ────────────────────────────────────────────────────────────
print("Loading win margin data...")

# ── House: MIT Election Lab tab file (2024) ───────────────────────────────────
def load_mit_house(path):
    try:
        t = pd.read_csv(path, sep=None, engine="python")
        t.columns = [c.lower().strip() for c in t.columns]
        t = t[(t["year"] == 2024) & (t["stage"].str.upper() == "GEN") & (t["writein"] != True)]
        t["candidatevotes"] = pd.to_numeric(t["candidatevotes"], errors="coerce")
        t = t.dropna(subset=["candidatevotes"])
        print(f"  House tab: {len(t)} rows")
        return t
    except FileNotFoundError:
        print(f"  Not found: {path}")
        return None

house_tab = load_mit_house("1976-2024-house.tab")

def build_margin_map(tab, group_cols):
    if tab is None:
        return {}
    margin_map = {}
    agg = tab.groupby(group_cols + ["candidate"], as_index=False)["candidatevotes"].sum()
    for _, race in agg.groupby(group_cols):
        race = race.sort_values("candidatevotes", ascending=False)
        total = race["candidatevotes"].sum()
        if total == 0:
            continue
        winner = race.iloc[0]
        runner_pct = (race.iloc[1]["candidatevotes"] / total * 100) if len(race) > 1 else 0
        margin = round(winner["candidatevotes"] / total * 100 - runner_pct, 2)
        margin_map[str(winner["candidate"]).upper().strip()] = margin
    return margin_map

house_margins = build_margin_map(house_tab, ["state_po", "district"])
print(f"  House margins: {len(house_margins)} races")

# ── Senate: Wikipedia results for 2020, 2022, 2024 ───────────────────────────
# Senate classes: Class 2 ran 2020, Class 3 ran 2022, Class 1 ran 2024
# We use the congress-legislators data (already loaded) to determine each
# senator's election year from their term start date.
senator_election_years = {}
for leg in legislators:
    term = leg["terms"][-1]
    if term.get("type") != "sen":
        continue
    last  = leg["name"]["last"]
    first = leg["name"].get("first", "")
    # term start year determines which election they just won
    start_year = int(str(term.get("start", "2000"))[:4])
    # senators start Jan 3 of odd years: 2021->2020, 2023->2022, 2025->2024
    election_year = start_year - 1
    key = f"{last.upper()}, {first.upper()}"
    senator_election_years[key] = election_year

needed_years = set(senator_election_years.values())
print(f"  Senate election years needed: {sorted(needed_years)}")

def fetch_senate_wikipedia(year):
    """
    Fetch senate results from Wikipedia summary page for a given year.
    Returns dict: 'LAST, FIRST' -> win_margin_pct
    """
    url = f"https://en.wikipedia.org/wiki/{year}_United_States_Senate_elections"
    try:
        tables = pd.read_html(url, flavor="lxml")
    except Exception:
        try:
            tables = pd.read_html(url)
        except Exception as e:
            print(f"  Wikipedia {year} senate: failed ({e})")
            return {}

    margin_map = {}
    for tbl in tables:
        tbl.columns = [str(c).lower().strip() for c in tbl.columns]
        # look for a table with vote share / margin columns
        has_pct  = any("%" in c or "pct" in c or "share" in c for c in tbl.columns)
        has_name = any("candidate" in c or "nominee" in c or "senator" in c for c in tbl.columns)
        if not (has_pct and has_name):
            continue

        # find the name column and the best numeric % column
        name_col = next(c for c in tbl.columns if "candidate" in c or "nominee" in c or "senator" in c)
        pct_cols = [c for c in tbl.columns if "%" in c or "pct" in c or "share" in c]
        if not pct_cols:
            continue

        for _, row in tbl.iterrows():
            raw_name = str(row.get(name_col, "")).strip()
            if not raw_name or raw_name.lower() in ("nan", "candidate", "nominee"):
                continue
            # Wikipedia names are "First Last" — convert to "LAST, FIRST"
            parts = raw_name.split()
            if len(parts) < 2:
                continue
            key = f"{parts[-1].upper()}, {parts[0].upper()}"

            # try to get margin directly, else we'll skip (no runner-up % here easily)
            for col in pct_cols:
                val = str(row[col]).replace("%", "").strip()
                try:
                    margin_map[key] = float(val)
                    break
                except ValueError:
                    pass

    print(f"  Wikipedia {year} senate: parsed {len(margin_map)} entries (raw %)")
    return margin_map

# For a clean margin we need winner% - runner-up% per race.
# Wikipedia summary tables often show only the winner's share, so we scrape
# per-state pages to get both candidates.
def fetch_senate_margins_by_state(year):
    """Scrape each state's senate election page to get proper margins."""
    import urllib.parse
    margin_map = {}

    # Get state list from the summary page
    url = f"https://en.wikipedia.org/wiki/{year}_United_States_Senate_elections"
    try:
        tables = pd.read_html(url)
    except Exception as e:
        print(f"  Could not load {year} senate summary: {e}")
        return {}

    # Find a table with state names
    state_table = None
    for t in tables:
        t.columns = [str(c).lower() for c in t.columns]
        if any("state" in c for c in t.columns):
            state_table = t
            break

    if state_table is None:
        return {}

    state_col = next(c for c in state_table.columns if "state" in c)
    states = state_table[state_col].dropna().unique()

    for state in states:
        state_clean = str(state).strip()
        if not state_clean or state_clean.lower() in ("state", "nan"):
            continue
        state_url_name = urllib.parse.quote(
            f"{year}_United_States_Senate_election_in_{state_clean.replace(' ', '_')}"
        )
        page_url = f"https://en.wikipedia.org/wiki/{state_url_name}"
        try:
            tbls = pd.read_html(page_url)
            for t in tbls:
                t.columns = [str(c).lower() for c in t.columns]
                vote_col = next((c for c in t.columns if "votes" in c), None)
                name_col = next((c for c in t.columns if "candidate" in c or "nominee" in c), None)
                if not vote_col or not name_col:
                    continue
                t[vote_col] = pd.to_numeric(t[vote_col].astype(str).str.replace(",", ""), errors="coerce")
                t = t.dropna(subset=[vote_col]).sort_values(vote_col, ascending=False)
                if len(t) < 1:
                    continue
                total = t[vote_col].sum()
                if total == 0:
                    continue
                winner_name = str(t.iloc[0][name_col]).strip()
                winner_pct  = t.iloc[0][vote_col] / total * 100
                runner_pct  = (t.iloc[1][vote_col] / total * 100) if len(t) > 1 else 0
                margin = round(winner_pct - runner_pct, 2)
                parts = winner_name.split()
                if len(parts) >= 2:
                    key = f"{parts[-1].upper()}, {parts[0].upper()}"
                    margin_map[key] = margin
                break
            time.sleep(0.3)
        except Exception:
            pass

    print(f"  Wikipedia {year} senate by-state: {len(margin_map)} margins")
    return margin_map

senate_margins = {}
for yr in sorted(needed_years):
    yr_margins = fetch_senate_margins_by_state(yr)
    senate_margins.update(yr_margins)

all_margins = {**house_margins, **senate_margins}
print(f"  Total margin map: {len(all_margins)} winners")

def get_margin(csv_name):
    """Match 'Jimmy Gomez' -> 'GOMEZ, JIMMY' style keys in all_margins."""
    parts = csv_name.strip().split()
    if not parts:
        return None
    last  = parts[-1].upper()
    first = parts[0].upper() if len(parts) > 1 else ""

    # exact: "LAST, FIRST"
    key = f"{last}, {first}"
    if key in all_margins:
        return all_margins[key]

    # partial: any key starting with LAST
    candidates = {k: v for k, v in all_margins.items() if k.startswith(last + ",")}
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    if len(candidates) > 1:
        # pick closest first name
        best = get_close_matches(key, candidates.keys(), n=1, cutoff=0.6)
        if best:
            return candidates[best[0]]
    return None

df["win_margin_pct"] = df["name"].apply(get_margin)

# ── 6. Merge with margins.csv if it exists, then save ────────────────────────
out_cols = ["frame", "attractiveness_score", "party", "district", "win_margin_pct"] + FEC_FIELDS
out = df[out_cols].copy()

import os
if os.path.exists("margins.csv"):
    print("Merging margins.csv...")
    margins = pd.read_csv("margins.csv")
    # margins.csv win_margin_pct takes priority over the placeholder column
    out = out.drop(columns=["win_margin_pct"]).merge(margins, on="frame", how="left")
    # reorder so win_margin_pct is after party
    cols = ["frame", "attractiveness_score", "party", "district", "win_margin_pct"] + FEC_FIELDS
    out = out[cols]
    print(f"  Margin coverage after merge: {out['win_margin_pct'].notna().sum()} / {len(out)}")
else:
    print("margins.csv not found — run get_margins.py to populate win_margin_pct")

out.to_csv("scores_enriched.csv", index=False)

print(f"\nDone. scores_enriched.csv written.")
print(out[["frame","attractiveness_score","party","win_margin_pct","total_funding","pac_contributions","individual_itemized"]].head(10).to_string())
print(f"\nParty coverage:            {out['party'].notna().sum()} / {len(out)}")
print(f"Total funding coverage:    {out['total_funding'].notna().sum()} / {len(out)}")
print(f"PAC contributions:         {out['pac_contributions'].notna().sum()} / {len(out)}")
print(f"Individual (itemized):     {out['individual_itemized'].notna().sum()} / {len(out)}")
print(f"Individual (small donor):  {out['individual_unitemized'].notna().sum()} / {len(out)}")
print(f"Margin coverage:           {out['win_margin_pct'].notna().sum()} / {len(out)}")
