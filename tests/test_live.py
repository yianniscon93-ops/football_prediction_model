import numpy as np
import pandas as pd

from footy_prediction_model.data import load_matches
from footy_prediction_model.live import fit_weight, ledger_report, live_dir, paired_test, prob_at_least


def test_sources_combine_and_reference_beats_results_feed(tmp_path):
    (tmp_path / "ENG_1_premier-league").mkdir()
    pd.DataFrame([dict(gw=1, date="2026-08-21", home="Arsenal", away="Coventry", ft_home=3, ft_away=0)]).to_csv(
        tmp_path / "ENG_1_premier-league" / "r.csv", index=False)
    pd.DataFrame([dict(Division="E0", MatchDate="2026-08-21", HomeTeam="Arsenal", AwayTeam="Coventry", FTHome=3,
                       FTAway=0, HomeElo=2000, AwayElo=1600, OddHome=1.2)]).to_csv(tmp_path / "hist.csv", index=False)
    pd.DataFrame([dict(Div="E0", Date="21/08/2026", HomeTeam="Arsenal", AwayTeam="Coventry", FTHG=3, FTAG=0,
                       AvgH=1.21, AvgD=7, AvgA=13, HxG=2.4, AxG=0.3)]).to_csv(
        tmp_path / "odds.csv", index=False, encoding="utf-8-sig")
    paths = [str(tmp_path / "hist.csv"), str(tmp_path / "odds.csv"),
             str(tmp_path / "ENG_1_premier-league" / "r.csv")]      # results feed last must not win
    m = load_matches(paths)
    assert len(m) == 1
    r = m.iloc[0]
    assert (r.home_xg, r.odds_h, r.home_elo) == (2.4, 1.21, 2000)


def test_exact_win_chance():
    assert abs(prob_at_least([.5, .5], 1) - .75) < 1e-12
    assert abs(prob_at_least([.6, .7], 2) - .42) < 1e-12


def test_paired_test_detects_only_real_gaps():
    rng = np.random.default_rng(0)
    base = rng.normal(1, .5, 4000)
    assert paired_test(base + rng.normal(.05, .3, 4000), base)["p"] < .001
    assert paired_test(base + rng.normal(0, .3, 4000), base)["p"] > .01


def test_weight_follows_whoever_is_right():
    rng = np.random.default_rng(1)
    n = 4000
    true, other = rng.dirichlet([6, 4, 5], n), rng.dirichlet([6, 4, 5], n)
    y = np.array([rng.choice(3, p=p) for p in true])
    o = rng.uniform(.4, .7, n)
    df = pd.DataFrame({"res": np.array(["1", "X", "2"])[y], "over25": (rng.random(n) < o).astype(int),
                       "p_O2.5": o, "q_O2.5": o})
    for i, k in enumerate("1X2"):
        df[f"p_{k}"], df[f"q_{k}"] = other[:, i], true[:, i]
    assert abs(fit_weight(df)[0]) < .15          # market right -> weight near 0
    sw = df.rename(columns=lambda c: {"p": "q", "q": "p"}[c[0]] + c[1:] if c[:2] in ("p_", "q_") else c)
    assert abs(fit_weight(sw)[0] - 1) < .15      # model right -> weight near 1


def test_ledger_and_old_logs_merge(tmp_path):
    p = tmp_path / "slips.csv"
    pd.DataFrame({"slip": ["a", "a", "b"], "odds": [1.5, 1.2, 2.0], "won": [1, 0, 1]}).to_csv(p, index=False)
    rep = ledger_report(str(p))
    assert "| a | 2 | 1 | 1.80 | lost |" in rep and "Legs won: 2 of 3" in rep
    data, live = tmp_path / "data", tmp_path / "live"
    data.mkdir()
    row = dict(date="2026-11-08", league="E0", home="A", away="B")
    pd.DataFrame([row]).to_csv(data / "review_log.csv", index=False)
    live_dir(str(data), str(live)); live_dir(str(data), str(live))
    assert len(pd.read_csv(live / "review_log.csv")) == 1
