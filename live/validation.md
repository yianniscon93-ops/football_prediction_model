# Validation: 15 Aug 2026 to 27 Dec 2026

744 matches the model was not tuned on; every prediction uses earlier matches only.

## Against the market

Gap = log-loss minus the market's (negative is better).

| Test | Matches | Gap | 95% range | p | Verdict | Matches needed* |
|---|---|---|---|---|---|---|
| Model, 1X2 | 744 | +0.0169 | +0.0053 to +0.0284 | 0.004 | worse | 711 |
| Model, O/U 2.5 | 744 | +0.0141 | +0.0052 to +0.0231 | 0.002 | worse | 613 |
| Blend (-16% model), 1X2 + O/U | 744 | -0.0009 | -0.0034 to +0.0016 | 0.462 | no clear difference | 10,772 |

*To detect a gap of this size 4 times out of 5.

## Learned model weight

- Earlier seasons (3482 matches): -0.16 ± 0.16
- With this season added (4226 matches): -0.17 ± 0.14
- 0 = follow the price only, 1 = follow the model only.

**Decision: keep the market price as the probability. The blend has not beaten it on unseen matches.**

## Legs in the parlay range (fair chance 55-84%)

| Group | Legs | Won | Market expected | p |
|---|---|---|---|---|
| All | 790 | 65.6% | 64.3% | 0.46 |
| Model 10+ pts below market | 126 | 66.7% | 66.4% | 0.95 |
| Within 10 pts | 660 | 65.3% | 63.9% | 0.46 |
| Model 10+ pts above market | 4 | 75.0% | 58.7% | 0.51 |
