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

- **Features per game:** recent level (last 1/3/7 days), robust log-growth
  slopes (OLS and Theil–Sen over several windows, plus a spike-cleaned slope
  that drops the single biggest day), growth ratios, acceleration, spike
  shape (biggest-day share, days since the peak, last day vs peak), up-day
  fraction, volatility, favorites rate and session length as staying-power
  signals, age/launch handling for games younger than the 14-day window,
  and exponential 30-day projections (plain, growth-decayed, and
  staying-power-scaled) measured against the visits still needed.
- **Week context:** platform drift estimated from established games
  (visits >= 25,000) — median log growth of the second week vs the first —
  separates quiet, normal, viral and no-breakout weeks and feeds both the
  projections and the models.
- **Models:** an ensemble fitted on the 12 public practice snapshots —
  ridge regression on log future visits (converted to a breakout
  probability through the visits still needed), logistic regression, and
  gradient-boosted trees — combined and calibrated by grouped
  leave-one-snapshot-out cross-validation. Fitted weights are embedded as
  compact literals in `main.py`.
- **List selection:** candidates are ranked by breakout probability, then
  the list length (0–10) is chosen by an exact expected-points optimizer:
  for each length it enumerates pick outcomes, folds in a Poisson-binomial
  distribution of the total breakout count, and maximizes the expected
  score across the 0.2/0.4/0.6 pass bars, with the empty list competing on
  its no-breakout-week value. This keeps quiet weeks short, fills viral
  weeks, and stays silent when nothing looks likely to break out.

Output is deterministic (two runs byte-identical) and each snapshot is
processed well inside the 2-second cap.

License: MIT (see LICENSE).
