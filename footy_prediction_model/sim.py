"""Monte Carlo for a matchday: simulate every scoreline, settle every leg and ticket.

Each match gets a scoreline grid from the goals its fair 1X2 + O/U 2.5 prices imply,
rescaled so its 1/X/2 and Over 2.5 totals equal those prices exactly.
Each run draws one score per match and settles all legs on it, so legs on the same
match stay consistent and tickets that share a matchday are scored together.
Matches are drawn independently of each other.

  python -m footy_prediction_model simulate --data data --from 2027-01-02 --to 2027-01-03
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .markets import score_matrix

DERIVED = {"O1.5", "O3.5", "U3.5", "U4.5", "BTTS_Y", "BTTS_N", "H_SCORE", "A_SCORE"}  # priced from implied goals
SKIP = {"X"}
LEG_BAND = (1.25, 1.75)        # fair odds a ticket leg may have
MARGIN = 1.05                  # Min odds = fair odds / 1.05


def settle_vec(key: str, hg: np.ndarray, ag: np.ndarray) -> np.ndarray:
    """Vector version of watch.settle."""
    t = hg + ag
    rules = {"1": hg > ag, "X": hg == ag, "2": hg < ag, "1X": hg >= ag, "X2": hg <= ag, "12": hg != ag,
             "BTTS_Y": (hg > 0) & (ag > 0), "BTTS_N": ~((hg > 0) & (ag > 0)),
             "H_SCORE": hg > 0, "A_SCORE": ag > 0}
    if key in rules:
        return rules[key]
    if key[0] in "OU":
        line = float(key[1:])
        return t > line if key[0] == "O" else t < line
    raise ValueError(f"unknown market {key}")


def calibrate(M: np.ndarray, p1: float, px: float, p2: float, po25: float, rounds: int = 50) -> np.ndarray:
    """Rescale a scoreline grid until its 1/X/2 and Over 2.5 totals equal the fair
    prices exactly (iterative proportional fitting), so quoted legs settle at the
    quoted probability and derived markets stay consistent with them."""
    i, j = np.indices(M.shape)
    res = [(i > j, p1), (i == j, px), (i < j, p2)]
    ou = [(i + j > 2.5, po25), (i + j < 2.5, 1 - po25)]
    M = M / M.sum()
    for _ in range(rounds):
        for part in (res, ou):
            for mask, target in part:
                M[mask] *= target / M[mask].sum()
    return M


# -------------------------------------------------------------------- tickets
def build_tickets(legs: pd.DataFrame, target: float = 8.0, n_tickets: int = 3,
                  sizes=(7, 7, 6)) -> list[pd.DataFrame]:
    """Disjoint tickets whose Min odds multiply to at least `target`.

    One leg per fixture. A ticket of n legs needs fair odds near (target * 1.05^n)^(1/n)
    per leg; the aim rises in small steps until the ticket clears the target. Prices
    quoted directly (1X2, double chance, O/U 2.5) are preferred to derived ones.
    v3.1 Unders, thin data and draws are left out."""
    L = legs.dropna(subset=["fair_p"]).copy()
    L = L[~L["key"].isin(SKIP) & ~L["reason"].fillna("").str.contains("v3.1|thin")]
    L = L[L["fair_odds"].between(*LEG_BAND)]
    used: set = set()
    out = []
    for k in range(n_tickets):
        n = sizes[min(k, len(sizes) - 1)]
        pool = L[~L["match_id"].isin(used)]
        if pool["match_id"].nunique() < n:
            break
        aim = (target * MARGIN ** n) ** (1 / n)
        best = None
        for _ in range(150):
            d = (np.log(pool["fair_odds"]) - math.log(aim)).abs() + 0.02 * pool["key"].isin(DERIVED)
            pick = pool.assign(_d=d).sort_values("_d").groupby("match_id", sort=False).head(1).head(n)
            best = pick
            if pick["min_odds"].prod() >= target:
                break
            aim *= 1.003
        if best is None or best["min_odds"].prod() < target:
            break
        used |= set(best["match_id"])
        out.append(best.drop(columns="_d").sort_values("kickoff").reset_index(drop=True))
    return out


# ----------------------------------------------------------------- simulation
def simulate(views: pd.DataFrame, tickets: list[pd.DataFrame], rho: float = 0.0,
             n: int = 200_000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    scores, matches = {}, []
    for _, v in views.iterrows():
        fp = v.get("fair_P")
        if not isinstance(fp, dict):
            continue
        M = calibrate(score_matrix(fp["_lh"], fp["_la"], rho), fp["1"], fp["X"], fp["2"], fp["O2.5"])
        idx = rng.choice(M.size, size=n, p=M.ravel())
        hg, ag = np.divmod(idx, M.shape[1])
        scores[v["match_id"]] = (hg, ag)
        top = np.bincount(idx, minlength=M.size).argsort()[::-1][:3]
        matches.append({"kickoff": v["kickoff"], "league": v["league"], "fixture": v["fixture"],
                        "xg": f"{fp['_lh']:.1f}-{fp['_la']:.1f}",
                        "p1": float((hg > ag).mean()), "px": float((hg == ag).mean()),
                        "p2": float((hg < ag).mean()), "po25": float((hg + ag > 2.5).mean()),
                        "pbtts": float(((hg > 0) & (ag > 0)).mean()),
                        "scores": ", ".join(f"{i // M.shape[1]}-{i % M.shape[1]} "
                                            f"{(idx == i).mean():.0%}" for i in top)})
    res = {"n": n, "matches": pd.DataFrame(matches), "tickets": []}
    wins = []
    for t in tickets:
        hit = np.column_stack([settle_vec(str(k), *scores[m]) for k, m in zip(t["key"], t["match_id"])])
        k = hit.sum(1)
        win = k == len(t)
        wins.append(win)
        p = float(win.mean())
        res["tickets"].append({
            "p_win": p, "se": math.sqrt(p * (1 - p) / n), "exact": float(t["fair_p"].prod()),
            "leg_p": hit.mean(0), "dist": np.bincount(k, minlength=len(t) + 1) / n,
            "min_odds": float(t["min_odds"].prod()), "fair_odds": float(t["fair_odds"].prod())})
    if wins:
        W = np.column_stack(wins)
        pay = W @ np.array([t["min_odds"] for t in res["tickets"]])     # 1 unit per ticket
        res["any"] = float(W.any(1).mean())
        res["n_won"] = np.bincount(W.sum(1), minlength=len(tickets) + 1) / n
        res["ev"] = float(pay.mean() / len(tickets) - 1)
        res["p_profit"] = float((pay > len(tickets)).mean())
    return res


def format_sim(views, tickets, res, notes, start, end) -> str:
    n = res["n"]
    L = [f"# Weekend simulation - {start:%a %d %b} to {end:%a %d %b %Y}\n",
         f"{n:,} simulated matchdays. Probabilities are the market's fair prices; kick-offs in Cyprus time. "
         "Every ticket at these odds is a long shot by construction: the tickets are equal in risk, not tiers.\n"]
    for nm, t, r in zip([f"Ticket {i + 1}" for i in range(len(tickets))], tickets, res["tickets"]):
        L += [f"## {nm}: {len(t)} legs, odds {r['min_odds']:.1f} at Min odds ({r['fair_odds']:.1f} fair)\n",
              "| Kick-off | Lg | Fixture | Leg | Fair odds | Min odds | Hit in sims | Model | |", "|---|---|---|---|---|---|---|---|---|"]
        for (_, g), lp in zip(t.iterrows(), r["leg_p"]):
            ko = pd.Timestamp(g["kickoff"])
            L.append(f"| {ko:%a %H:%M} | {g['league']} | {g['fixture']} | {g['leg']} | {g['fair_odds']:.2f} | "
                     f"**{g['min_odds']:.2f}** | {lp:.1%} | {g['model_p']:.0%} | "
                     f"{'check team news' if g['model_p'] - g['fair_p'] <= -0.10 else ''} |")
        d = r["dist"]
        weak = t.iloc[int(np.argmin(r["leg_p"]))]
        L += [f"\n- Wins in {r['p_win']:.1%} of runs (±{1.96 * r['se']:.1%}); exact product {r['exact']:.1%}.",
              f"- One leg short in {d[-2]:.1%}; two or more short in {d[:-2].sum():.1%}.",
              f"- Weakest link: {weak['fixture']} {weak['leg']}.\n"]
    if "any" in res:
        k = len(tickets)
        L += ["## All tickets together (same stake on each)\n",
              f"- At least one wins: {res['any']:.1%}. None: {res['n_won'][0]:.1%}. Two or more: {res['n_won'][2:].sum():.2%}.",
              f"- Profit in {res['p_profit']:.1%} of runs. Expected return at Min odds: {res['ev']:+.0%}; "
              f"at fair odds: 0%."]
    m = res["matches"].sort_values("kickoff")
    L += ["\n## Every match\n", "| Kick-off | Lg | Fixture | Goals | 1 / X / 2 | Over 2.5 | Both score | Top scores |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {pd.Timestamp(r['kickoff']):%a %H:%M} | {r['league']} | {r['fixture']} | {r['xg']} | "
                 f"{r['p1']:.0%} / {r['px']:.0%} / {r['p2']:.0%} | {r['po25']:.0%} | {r['pbtts']:.0%} | {r['scores']} |")
    if notes:
        L += ["\n## Notes\n"] + [f"- {x}" for x in notes]
    return "\n".join(L)
