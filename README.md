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

- **Features per game (112):** recent levels (last 1/2/3/5/7 days), robust
  log-growth slopes (OLS over several windows, recency-weighted OLS,
  Theil–Sen, and a spike-cleaned slope that drops the single biggest day),
  growth ratios and acceleration, spike shape (biggest-day share, days
  since the peak, drop from peak), up-day fraction and streaks, fit R²,
  favorites rate and session length as staying-power signals (absolute and
  relative to the snapshot median), age/launch handling for games younger
  than the 14-day window, exponential 30-day projections (plain,
  growth-decayed, staying-power-scaled) measured against the visits still
  needed, the constant growth rate that would exactly reach 100k and the
  margin above it, and within-snapshot percentile ranks.
- **Week context:** platform drift estimated from established games
  (visits >= 25,000) — median log growth of the second week vs the first,
  plus the eligible pool's slope spread — separates quiet, normal, viral
  and no-breakout weeks and feeds both the projections and the models.
- **Models:** four gradient-boosted tree models fitted on the 12 public
  practice snapshots (depth-2, depth-3 and depth-4 logistic boosters and
  a depth-3 regression on log future visits), each Platt-calibrated on
  grouped leave-one-snapshot-out predictions and combined by a stacked
  logistic layer. The ensemble and its calibration were selected by
  grouped leave-one-snapshot-out cross-validation (19/69 hidden-style
  points out-of-fold: 2 points per passed 0.2/0.4/0.6 bar on breakout
  weeks, 5 per correctly empty no-breakout week; the shipped model is
  then refit on all 12 snapshots, and on those practice snapshots it
  passes the 0.4 bar on every case). Fitted weights are embedded as
  compact literals in `main.py`.
- **List selection:** candidates are ranked by breakout probability, then
  the list length (0–10) is chosen by an exact expected-points optimizer:
  for each length it enumerates pick outcomes, folds in a
  Poisson-binomial distribution of the remaining breakout count
  conditioned on those outcomes, and maximizes the expected score across
  the 0.2/0.4/0.6 pass bars, with the empty list competing on its
  no-breakout-week value. This keeps quiet weeks short, fills viral
  weeks, and stays silent when nothing looks likely to break out.

Output is deterministic (two runs byte-identical) and each snapshot is
processed in about 0.3 seconds, well inside the 2-second cap.

License: MIT (see LICENSE).
