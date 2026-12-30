"""Early prices for fixtures football-data.co.uk has not priced yet.

football-data's fixtures.csv only lists the next round, usually from Friday. For a
midweek look at the weekend this reads BetExplorer's public fixture pages instead:
average 1X2 across its listed bookmakers, plus one bookmaker's Over/Under 2.5.
These are bookmaker prices (margin removed later), not the exchange: re-run the scan
once fixtures.csv has the round.

Plain requests with an honest client name, about 2 a second; robots.txt allows these pages.
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

BASE = "https://www.betexplorer.com"
UA = {"User-Agent": "footy_prediction_model/0.2 (research script)"}
LEAGUE_PATH = {"E0": "england/premier-league", "SP1": "spain/laliga", "I1": "italy/serie-a",
               "F1": "france/ligue-1", "D1": "germany/bundesliga"}
CET_TO_CY = pd.Timedelta(hours=1)        # the site shows Central European time
# site name -> football-data name, where fuzzy matching would pick the wrong club
NAMES = {"Manchester Utd": "Man United", "Manchester City": "Man City", "Nottingham": "Nott'm Forest",
         "Atl. Madrid": "Ath Madrid", "Ath Bilbao": "Ath Bilbao", "Real Sociedad": "Sociedad",
         "Dep. La Coruna": "La Coruna", "Dep. A Coruna": "La Coruna", "Racing Santander": "Santander", "Betis": "Betis",
         "Rayo Vallecano": "Vallecano", "Espanyol": "Espanol", "Celta Vigo": "Celta",
         "AC Milan": "Milan", "AS Roma": "Roma", "Paris SG": "Paris SG", "PSG": "Paris SG",
         "Inter": "Inter", "Tottenham": "Tottenham", "Paris FC": "Paris FC"}

_ROW = re.compile(r"<tr>\s*<td class=\"table-main__datetime\">(?P<dt>[^<]*)</td>(?P<body>.*?)</tr>", re.S)
_MATCH = re.compile(r'href="(?P<url>/football/[^"]+/(?P<id>[A-Za-z0-9]{8})/)" class="in-match">'
                    r"<span>(?P<h>[^<]+)</span> - <span>(?P<a>[^<]+)</span>")
_ODD = re.compile(r'data-odd="([0-9.]+)"')


def parse_fixtures(html: str, league: str) -> pd.DataFrame:
    """Fixture rows of a league's /fixtures/ page. A blank time repeats the row above."""
    recs, last = [], pd.NaT
    for m in _ROW.finditer(html):
        dt = pd.to_datetime(m["dt"].strip(), format="%d.%m.%Y %H:%M", errors="coerce")
        last = dt if pd.notna(dt) else last
        mt = _MATCH.search(m["body"])
        odds = [float(x) for x in _ODD.findall(m["body"])]
        if not mt or pd.isna(last):
            continue
        o = odds[:3] if len(odds) >= 3 else [np.nan] * 3
        recs.append({"league": league, "kickoff": last + CET_TO_CY, "date": last.normalize(),
                     "home": NAMES.get(mt["h"].strip(), mt["h"].strip()),
                     "away": NAMES.get(mt["a"].strip(), mt["a"].strip()),
                     "avg_1": o[0], "avg_x": o[1], "avg_2": o[2], "_id": mt["id"], "_url": mt["url"]})
    return pd.DataFrame(recs)


def parse_ou25(html: str) -> tuple[float, float]:
    """(over, under) at total 2.5: the bookmaker row with the lowest margin."""
    best = (np.nan, np.nan)
    for row in re.findall(r"<tr[^>]*data-bid.*?</tr>", html, re.S):
        if not re.search(r"doubleparameter\">\s*2\.5\s*<", row):
            continue
        o = [float(x) for x in _ODD.findall(row)]
        if len(o) >= 2 and min(o[:2]) > 1 and (np.isnan(best[0]) or 1 / o[0] + 1 / o[1] < 1 / best[0] + 1 / best[1]):
            best = (o[0], o[1])
    return best


def fetch_early_prices(leagues: list[str], start, end, pause: float = 0.5) -> pd.DataFrame:
    """Fixtures from start to end (inclusive) in the scan's price format (avg_* columns)."""
    import requests
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    with requests.Session() as s:
        s.headers.update(UA)
        for lg in [l for l in leagues if l in LEAGUE_PATH]:
            r = s.get(f"{BASE}/football/{LEAGUE_PATH[lg]}/fixtures/", timeout=30)
            r.raise_for_status()
            fx = parse_fixtures(r.text, lg)
            if fx.empty:
                continue
            fx = fx[fx["date"].between(start, end)].copy()
            ou = []
            for _, f in fx.iterrows():
                time.sleep(pause)
                try:
                    j = s.get(f"{BASE}/match-odds/{f['_id']}/1/ou/odds/?lang=en", timeout=30,
                              headers={"Referer": BASE + f["_url"]}).json()
                    ou.append(parse_ou25(j.get("odds", "")))
                except Exception:  # noqa: BLE001
                    ou.append((np.nan, np.nan))
            fx["avg_o"], fx["avg_u"] = [x[0] for x in ou], [x[1] for x in ou]
            out.append(fx.drop(columns=["_id", "_url"]))
    cols = ["league", "date", "kickoff", "home", "away", "avg_1", "avg_x", "avg_2", "avg_o", "avg_u"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)
