import itertools

import numpy as np
import pandas as pd

from footy_prediction_model.markets import market_probs, score_matrix
from footy_prediction_model.prices import parse_fixtures, parse_ou25
from footy_prediction_model.sim import build_tickets, calibrate, settle_vec, simulate
from footy_prediction_model.watch import settle

KEYS = ["1", "X", "2", "1X", "X2", "12", "O1.5", "O2.5", "U3.5", "U4.5", "BTTS_Y", "BTTS_N", "H_SCORE", "A_SCORE"]


def test_settle_vec_matches_settle():
    hg, ag = map(np.array, zip(*itertools.product(range(6), range(6))))
    for k in KEYS:
        assert list(settle_vec(k, hg, ag).astype(float)) == [settle(k, h, a) for h, a in zip(hg, ag)]


def _legs(n):
    rows = []
    for m in range(n):
        for key, p in (("1", .70), ("O1.5", .68), ("U3.5", .72), ("X", .25), ("12", .95)):
            rows.append(dict(match_id=m, kickoff="2027-01-02 17:00", league="E0", fixture=f"H{m} v A{m}", leg=key,
                             key=key, fair_p=p, fair_odds=1 / p, min_odds=np.floor(100 / p / 1.05) / 100,
                             model_p=p, reason="v3.1: H0 concede 2+/game" if key == "U3.5" else ""))
    return pd.DataFrame(rows)


def test_tickets_are_disjoint_and_clear_the_target():
    t = build_tickets(_legs(20), target=8, n_tickets=3)
    assert len(t) == 2            # 20 fixtures: 7 + 7, then too few left for a 6-leg ticket at these prices
    ids = [set(x["match_id"]) for x in t]
    assert not ids[0] & ids[1]
    for x in t:
        assert x["min_odds"].prod() >= 8 and x["match_id"].is_unique
        assert not x["key"].isin(["X", "U3.5", "12"]).any()      # draw, v3.1 Under, out-of-band leg


def test_calibrated_grid_reproduces_the_prices():
    M = calibrate(score_matrix(1.6, 1.1, -0.08), .50, .29, .21, .47)
    P = market_probs(M)
    assert np.allclose([P["1"], P["X"], P["2"], P["O2.5"], M.sum()], [.50, .29, .21, .47, 1], atol=1e-9)
    assert (M >= 0).all()


def test_ticket_size_is_adjustable():
    t = build_tickets(_legs(20), target=4, n_tickets=2, sizes=(9,))
    assert [len(x) for x in t] == [9, 9] and all(x["min_odds"].prod() >= 4 for x in t)


def test_simulation_matches_exact_and_keeps_same_match_legs_consistent():
    rho, lam = -0.05, [(1.8, 1.0), (1.2, 1.4)]
    views = pd.DataFrame([dict(match_id=i, kickoff="2027-01-02 17:00", league="E0", fixture=f"m{i}",
                               fair_P={"_lh": a, "_la": b, **{k: market_probs(score_matrix(a, b, rho))[k]
                                                              for k in ("1", "X", "2", "O2.5")}})
                          for i, (a, b) in enumerate(lam)])
    P = [market_probs(score_matrix(a, b, rho)) for a, b in lam]
    mk = lambda rows: pd.DataFrame([dict(match_id=m, key=k, fair_p=P[m][k], fair_odds=1 / P[m][k],  # noqa: E731
                                         min_odds=1 / P[m][k] / 1.05) for m, k in rows])
    r = simulate(views, [mk([(0, "1"), (1, "O1.5")]), mk([(0, "1X")]), mk([(0, "2")])], rho=rho, n=200_000, seed=1)
    a, b, c = r["tickets"]
    assert abs(a["p_win"] - P[0]["1"] * P[1]["O1.5"]) < 4 * a["se"] and abs(a["p_win"] - a["exact"]) < 4 * a["se"]
    assert abs(b["p_win"] - P[0]["1X"]) < 4 * b["se"]
    assert abs(r["any"] - (P[0]["1X"] + P[0]["2"])) < 1e-9      # 1X or 2 always lands: same simulated score
    assert abs(r["n_won"][3]) < 1e-12                          # "1" and "2" never both win
    m = r["matches"].iloc[0]
    assert abs(m["p1"] - P[0]["1"]) < 0.005 and abs(m["po25"] - P[0]["O2.5"]) < 0.005


def test_parse_early_prices():
    odd = lambda *xs: "".join(f'<td><button data-odd="{x}"></button></td>' for x in xs)  # noqa: E731
    row = lambda dt, slug, mid, h, a, *o: (  # noqa: E731
        f'<tr>\n<td class="table-main__datetime">{dt}</td><td><a href="/football/x/y/{slug}/{mid}/" '
        f'class="in-match"><span>{h}</span> - <span>{a}</span></a></td>{odd(*o)}</tr>')
    html = row("02.01.2027 16:00", "a-b", "AbCd1234", "Manchester Utd", "Hull", 1.5, 4, 6) + \
        row("&nbsp;", "c-d", "ZzYy9876", "Leeds", "Everton", 2, 3.4, 3.6)
    fx = parse_fixtures(html, "E0")
    assert list(fx["home"]) == ["Man United", "Leeds"] and fx["_id"].tolist() == ["AbCd1234", "ZzYy9876"]
    assert fx["kickoff"].tolist() == [pd.Timestamp("2027-01-02 17:00")] * 2       # CET -> Cyprus, time carried down
    assert fx.loc[1, ["avg_1", "avg_x", "avg_2"]].tolist() == [2, 3.4, 3.6]
    ou = lambda tot, o, u: (f'<tr data-bid="1"><td class="table-main__doubleparameter">{tot}</td>'  # noqa: E731
                            f'<td data-odd="{o}"></td><td data-odd="{u}"></td></tr>')
    assert parse_ou25(ou(1.5, 1.2, 4) + ou(2.5, 1.80, 1.95) + ou(2.5, 1.85, 2.0) + ou(3.5, 3, 1.3)) == (1.85, 2.0)
    assert np.isnan(parse_ou25(ou(3.5, 3, 1.3))[0])
