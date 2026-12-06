# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eggyjroot/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/eggyjroot/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty `u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500, 15 places paid, ends Mon Dec 7 2026 03:00 WIB / 2026-12-06T20:00Z).

`main.py` (Python 3.13, standard library only) reads a snapshot JSON from
`/input/<id>.in` and writes a ranked shortlist of at most 10 eligible game ids
(visits < 25,000) to `/output/<id>.out`: the games most likely to reach
100,000 visits within 30 days, likeliest first. An empty list is written when
the week looks like a no-breakout week.

## How it works

The snapshots are simulated with latent growth types (steady growers,
spike-fades, fading launches, flat games, late risers) under a week-level
platform drift, so the model is built around that mechanism rather than
around memorized practice outcomes.

- **Features per game (85):** daily log-growth estimated several ways
  (OLS over multiple windows, recency-weighted OLS, Theil–Sen, a
  spike-cleaned slope that drops the biggest day, and a Poisson
  log-linear slope that weights days by their counts), each shrunk
  toward the week drift by its precision (days observed and level);
  30-day projections from spike-robust recent levels with slightly
  decayed growth, scored against the visits still needed to reach
  100k, plus the constant growth rate that would exactly reach 100k
  and the margin above it; staying power (favorites rate, session
  length), spike shape, recent acceleration/flattening and last-day
  residuals, age/launch handling for games younger than the 14-day
  window, and within-snapshot percentile ranks.
- **Week context:** platform drift from established games
  (visits >= 25,000) separates no-breakout, quiet, normal and viral
  weeks almost cleanly. A Gaussian class posterior over the drift
  gives an expected breakout count and a no-breakout probability.
- **Model:** one ridge regression on log future 30-day visits (the
  practice outcomes expose every game's 30-day visits, so the
  continuous target carries far more signal than the ~68 binary
  breakouts). Breakout probability is the normal tail probability of
  clearing the visits still needed. Fitted weights are embedded as
  literals in `main.py`.
- **List selection:** the list length (0–10) is chosen by an exact
  expected-points optimizer over the 0.2/0.4/0.6 pass bars: pick
  outcomes are enumerated, the remaining breakout count follows a
  Poisson-binomial distribution, pick probabilities are partially
  anchored so their sum matches the week-kind-implied count, and the
  empty list competes on its no-breakout-week value.

## Validation

Honest nested grouped leave-one-snapshot-out cross-validation on the 12
public practice snapshots: every choice (shrinkage, growth decay,
ridge strength, regression target, calibration scale, anchoring,
model family) was selected by inner leave-one-snapshot-out CV inside
each training fold, so the held-out snapshot never influences its own
prediction. Scored in hidden-test points (2 per passed 0.2/0.4/0.6
bar on breakout weeks, 5 per correctly empty no-breakout week):

**55/69** — p01 6, p02 2, p03 6, p04 4, p05 4, p06 2, p07 4, p08 6,
p09 6, p10 5, p11 5, p12 5. The previous version of this entry
reported 67/69, but that number came from tuning on the same
snapshots it was evaluated on; its honest nested score was 19/69.
This rewrite trades in-sample fit for generalization: fitted on all
12 snapshots it scores 57/69 on them, and under the kit checker it
passes 11 of 13 public examples (the brief's example exactly
`["g114"]`; p02 at 0.296 and p06 at 0.354 fall below the 0.4 dev
bar — the honest model ranks a near-miss above a true breakout on
p02 and stops one pick short on p06, and forcing those flips would
mean memorizing the practice snapshots). Output is byte-identical
across runs and each snapshot runs in about 0.3–0.5 s, well under
the 2-second per-test cap.

### Practice table (final model, in-sample)

| id | breakouts T | score | points | list length | passes 0.4 dev bar |
|---|---|---|---|---|---|
| p01 | 2 | 0.613 | 6 | 2 | yes |
| p02 | 2 | 0.296 | 2 | 3 | no |
| p03 | 3 | 0.765 | 6 | 2 | yes |
| p04 | 5 | 0.553 | 4 | 3 | yes |
| p05 | 4 | 0.637 | 6 | 3 | yes |
| p06 | 7 | 0.354 | 2 | 6 | no |
| p07 | 15 | 0.568 | 4 | 9 | yes |
| p08 | 14 | 0.934 | 6 | 10 | yes |
| p09 | 16 | 0.779 | 6 | 10 | yes |
| p10 | 0 | 1.000 | 5 | 0 | yes |
| p11 | 0 | 1.000 | 5 | 0 | yes |
| p12 | 0 | 1.000 | 5 | 0 | yes |

In-sample total: 57/69. Honest nested out-of-fold total: 55/69.
The two dev-bar misses above (p02 0.296, p06 0.354) are reported
as-is; they are not tuned away.
