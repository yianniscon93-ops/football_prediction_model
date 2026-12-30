"""Live evidence: what this season's matches and our own slips say about the model.

  validate  walk-forward test on a season the model was never tuned on, with a paired
            significance test against the market. Also learns how much weight the model
            deserves next to the price: fitted on earlier seasons, tested on this one.
  ledger    every slip we placed (live/slips.csv), hits vs the break-even rate.

live/ is committed; data/ is not, so records kept there vanish with a cloud session.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .backtest import _add_market, run_backtest

EPS = 1e-12
KEYS = {"watchlist.csv": ["date", "league", "home", "away", "key"],
        "review_log.csv": ["date", "league", "home", "away"]}


def live_dir(data_dir: str, root: str = "live") -> str:
    """Committed log folder. Records an older version left in data/ are merged in."""
    os.makedirs(root, exist_ok=True)
    for name, key in KEYS.items():
        old, new = os.path.join(data_dir, name), os.path.join(root, name)
        if os.path.exists(old):
            parts = [pd.read_csv(p, dtype={"key": str, "leg": str}) for p in (new, old) if os.path.exists(p)]
            pd.concat(parts, ignore_index=True).drop_duplicates(key, keep="first").to_csv(new, index=False)
    return root


# ------------------------------------------------------------------ statistics
def paired_test(loss_a, loss_b) -> dict:
    """Mean of loss_a - loss_b per match (negative: a is better), 95% CI, two-sided p,
    and the matches needed to detect a gap this size with 80% power."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n, gap, sd = len(d), float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    z = gap / se if se > 0 else 0.0
    return {"n": n, "gap": gap, "lo": gap - 1.96 * se, "hi": gap + 1.96 * se, "z": z,
            "p": float(2 * norm.sf(abs(z))),
            "n_needed": math.ceil((2.8 * sd / abs(gap)) ** 2) if gap else float("inf")}


def prob_at_least(ps, k: int) -> float:
    """P(at least k wins) for independent legs with win chances ps (exact)."""
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[int(k):].sum())


def _arrays(bt):
    P = bt[["p_1", "p_X", "p_2"]].to_numpy(float)
    Q = bt[["q_1", "q_X", "q_2"]].to_numpy(float)
    y = bt["res"].map({"1": 0, "X": 1, "2": 2}).to_numpy()
    return P, Q, y, bt["p_O2.5"].to_numpy(float), bt["q_O2.5"].to_numpy(float), bt["over25"].to_numpy(int)


def pool(P, Q, w):
    """Log-linear pool: market^(1-w) * model^w. w=0 is the market, w=1 the model."""
    L = (P + EPS) ** w * (Q + EPS) ** (1 - w)
    return L / L.sum(1, keepdims=True)


def _losses(bt, w):
    P, Q, y, po, qo, over = _arrays(bt)
    l1 = -np.log(pool(P, Q, w)[np.arange(len(y)), y] + EPS)
    B = pool(np.column_stack([1 - po, po]), np.column_stack([1 - qo, qo]), w)
    l2 = -np.log(B[np.arange(len(y)), over] + EPS)
    return l1, l2


def fit_weight(bt) -> tuple[float, float]:
    """Model weight minimising 1X2 + O/U 2.5 log-loss, with its standard error."""
    f = lambda w: float(np.sum(_losses(bt, w)[0] + _losses(bt, w)[1]))  # noqa: E731
    w = float(minimize_scalar(f, bounds=(-0.5, 1.5), method="bounded").x)
    h = 0.05
    curv = (f(w + h) - 2 * f(w) + f(w - h)) / h ** 2
    return w, 1 / math.sqrt(curv) if curv > 0 else float("nan")


# ------------------------------------------------------------------- validate
def _window(matches, rows, cfg, start, end, refit):
    bt = run_backtest(matches, rows, cfg, start, end, refit_days=refit, verbose=False)
    if bt.empty:
        return bt
    bt = _add_market(bt[bt["known"] & (bt["date"] < pd.Timestamp(end))])
    return bt.dropna(subset=["q_O2.5"])


def validate(matches, rows, cfg, fit_start, start, end=None, refit_days=7) -> str:
    from joblib import Parallel, delayed
    start = pd.Timestamp(start)
    last = matches.loc[matches["hg"].notna(), "date"].max()
    end = pd.Timestamp(end) if end else last + pd.Timedelta(days=1)
    edges = [pd.Timestamp(fit_start)]
    while edges[-1] + pd.DateOffset(years=1) < start:
        edges.append(edges[-1] + pd.DateOffset(years=1))
    wins = [(a, b, 28) for a, b in zip(edges, edges[1:] + [start])] + [(start, end, refit_days)]
    bts = Parallel(n_jobs=min(len(wins), os.cpu_count() or 1))(
        delayed(_window)(matches, rows, cfg, a, b, r) for a, b, r in wins)
    return format_validation(pd.concat(bts[:-1], ignore_index=True), bts[-1])


def _row(name, t):
    verdict = "no clear difference" if t["p"] >= 0.05 else ("better" if t["gap"] < 0 else "worse")
    return (f"| {name} | {t['n']} | {t['gap']:+.4f} | {t['lo']:+.4f} to {t['hi']:+.4f} | {t['p']:.3f} | "
            f"{verdict} | {t['n_needed']:,} |")


def format_validation(fit: pd.DataFrame, test: pd.DataFrame) -> str:
    w, se = fit_weight(fit)
    m1, m2 = _losses(test, 1.0)
    q1, q2 = _losses(test, 0.0)
    b1, b2 = _losses(test, w)
    pooled = paired_test(b1 + b2, q1 + q2)
    w_all, se_all = fit_weight(pd.concat([fit, test], ignore_index=True))
    L = [f"# Validation: {test['date'].min():%d %b %Y} to {test['date'].max():%d %b %Y}\n",
         f"{len(test)} matches the model was not tuned on; every prediction uses earlier matches only.\n",
         "## Against the market\n",
         "Gap = log-loss minus the market's (negative is better).\n",
         "| Test | Matches | Gap | 95% range | p | Verdict | Matches needed* |", "|---|---|---|---|---|---|---|",
         _row("Model, 1X2", paired_test(m1, q1)), _row("Model, O/U 2.5", paired_test(m2, q2)),
         _row(f"Blend ({w:.0%} model), 1X2 + O/U", pooled),
         "\n*To detect a gap of this size 4 times out of 5.\n",
         "## Learned model weight\n",
         f"- Earlier seasons ({len(fit)} matches): {w:.2f} ± {1.96 * se:.2f}",
         f"- With this season added ({len(fit) + len(test)} matches): {w_all:.2f} ± {1.96 * se_all:.2f}",
         "- 0 = follow the price only, 1 = follow the model only.\n",
         "**Decision: " + ("use the blend; it beat the market on unseen matches.**"
                           if pooled["gap"] < 0 and pooled["p"] < 0.05 else
                           "keep the market price as the probability. The blend has not beaten it on unseen matches.**")]
    L += ["\n## Legs in the parlay range (fair chance 55-84%)\n",
          "| Group | Legs | Won | Market expected | p |", "|---|---|---|---|---|"]
    legs = []
    for sel, hit in (("1", test.res == "1"), ("2", test.res == "2"), ("O2.5", test.over25 == 1),
                     ("U2.5", test.over25 == 0)):
        legs.append(pd.DataFrame({"q": test[f"q_{sel}"], "p": test[f"p_{sel}"], "hit": hit.astype(int)}))
    legs = pd.concat(legs)
    legs = legs[legs.q.between(0.55, 0.84)]
    gap = legs.p - legs.q
    for name, g in (("All", legs), ("Model 10+ pts below market", legs[gap <= -0.10]),
                    ("Within 10 pts", legs[gap.abs() < 0.10]), ("Model 10+ pts above market", legs[gap >= 0.10])):
        if len(g):
            z = (g.hit.sum() - g.q.sum()) / math.sqrt((g.q * (1 - g.q)).sum())
            L.append(f"| {name} | {len(g)} | {g.hit.mean():.1%} | {g.q.mean():.1%} | {2 * norm.sf(abs(z)):.2f} |")
    return "\n".join(L)


# --------------------------------------------------------------------- ledger
def ledger_report(path: str = "live/slips.csv") -> str:
    """Our own legs. Each price sets a break-even rate (1/odds): beating it is the edge."""
    s = pd.read_csv(path)
    d = s[s["won"].notna()]
    be, won, n = 1 / d["odds"], int(d["won"].sum()), len(d)
    avg = be.mean()
    p = prob_at_least(be, won)
    tick = d.groupby("slip").agg(legs=("won", "size"), won=("won", "sum"), odds=("odds", "prod"))
    L = ["# Slip ledger\n", "| Slip | Legs | Won | Odds | Result |", "|---|---|---|---|---|"]
    for k, r in tick.iterrows():
        L.append(f"| {k} | {r.legs:.0f} | {r.won:.0f} | {r.odds:.2f} | {'won' if r.won == r.legs else 'lost'} |")
    need = math.ceil(2.8 ** 2 * avg * (1 - avg) / 0.05 ** 2)
    L += [f"\nLegs won: {won} of {n} ({won / n:.0%}). Break-even at these odds: {avg:.0%} ({be.sum():.1f} legs).",
          f"Chance of doing this well with no edge: {p:.1%}.",
          f"Proving a 5-point edge takes about {need} legs. Only valid if every slip is logged, losers included."]
    return "\n".join(L)
