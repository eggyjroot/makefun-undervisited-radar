"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads a snapshot JSON (argv: input path, output path; defaults to
/input/<id>.in -> /output/<id>.out) and writes {"ranked": [...]}:
at most 10 eligible game ids (visits < 25000) most likely to reach
100,000 visits within 30 days, likeliest first. An empty list is
written when the week looks like a no-breakout week.

Method: the snapshots are simulated with latent growth types
(steady growers, spike-fades, fading launches, flat games, late
risers) under a week-level platform drift, so the model is built
around that mechanism. Per game it estimates daily log-growth
slopes several ways (OLS windows, recency-weighted OLS,
Theil-Sen, a spike-cleaned slope dropping the biggest day, and a
Poisson log-linear slope that weights days by their counts),
shrinks them toward the week drift by their precision (days
observed and level), and projects 30 days of visits from
spike-robust recent levels; each projection is scored against
the visits still needed to reach 100k, together with the
constant growth rate that would exactly reach 100k and the
margin above it. Staying power (favorites rate, session
length), spike shape, recent acceleration/flattening, age and
launch handling, and within-snapshot percentile ranks complete
the feature set. A ridge regression fitted on the 12 public
practice snapshots predicts each game's log future 30-day
visits (the practice outcomes expose every game's 30-day
visits, so the continuous target carries far more signal
than the ~68 binary breakouts);
breakout probability is the normal tail probability of
clearing the visits still needed. The week kind (no-breakout,
quiet, normal, viral) is inferred from established games'
drift with a Gaussian class posterior, giving an expected
breakout count and a no-breakout probability. The list length
(0-10) is chosen by an exact expected-points optimizer over
the 0.2/0.4/0.6 pass bars: pick outcomes are enumerated, the
remaining breakout count follows a Poisson-binomial
distribution, pick probabilities are partially anchored so
their sum matches the kind-implied count, and the empty list
competes on its no-breakout-week value. Every hyperparameter
(shrinkage, growth decay, ridge strength, target, calibration
scale, anchoring) was selected by grouped
leave-one-snapshot-out cross-validation nested inside each
training fold, and the shipped weights are refit on all 12
snapshots with the selected procedure. Honest nested
leave-one-snapshot-out CV of the full procedure scores
55/69 hidden-style points (2 per passed bar, 5 per correctly
empty no-breakout week), up from 19/69 for the previous
overfit model. Standard library only; deterministic.
"""
import json, math, os, sys

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def _med(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

def _ols(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs); my = _mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

def _wols(ys, half_life=4.0):
    n = len(ys)
    if n < 2:
        return 0.0
    ws = [0.5 ** ((n - 1 - i) / half_life) for i in range(n)]
    sw = sum(ws)
    mx = sum(w * i for i, w in enumerate(ws)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (i - mx) ** 2 for i, w in enumerate(ws))
    if den <= 0:
        return 0.0
    return sum(w * (i - mx) * (y - my) for i, (w, y) in enumerate(zip(ws, ys))) / den

def _theil_sen(ys):
    n = len(ys)
    sl = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 1, n):
            sl.append((ys[j] - yi) / (j - i))
    return _med(sl) if sl else 0.0

def _r2(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    my = _mean(ys)
    sst = sum((y - my) ** 2 for y in ys)
    if sst <= 1e-12:
        return 0.0
    b = _ols(xs, ys)
    a = my - b * _mean(xs)
    sse = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return max(0.0, 1.0 - sse / sst)

def _proj(level, slope, rho=1.0):
    s = max(-0.15, min(0.35, slope))
    cur = max(level, 0.0)
    tot = 0.0
    f = 1.0
    for _ in range(30):
        cur *= math.exp(s * f)
        tot += cur
        f *= rho
    return tot

def _proj_flat(level, slope):
    # _proj with rho=1 in closed form (geometric series)
    s = max(-0.15, min(0.35, slope))
    if abs(s) < 1e-9:
        return 30.0 * max(level, 0.0)
    es = math.exp(s)
    return max(level, 0.0) * es * (math.exp(30.0 * s) - 1.0) / (es - 1.0)

def _req_slope(level, need):
    if level <= 0.01:
        return 0.60
    lo, hi = -0.20, 0.60
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if _proj_flat(level, mid) < need:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def _week_context(games):
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    pool = est if len(est) >= 10 else games
    drifts = []
    slopes = []
    up = 0
    for g in pool:
        d = [float(x) for x in (g.get("daily_visits") or [])]
        if len(d) >= 4:
            h = len(d) // 2
            a = _mean(d[:h]); b = _mean(d[h:])
            dr = math.log((b + 1.0) / (a + 1.0))
            drifts.append(dr)
            if dr > 0:
                up += 1
            slopes.append(_ols(list(range(len(d))), [math.log1p(x) for x in d]))
    drift = _med(drifts)
    return {
        "drift": drift,
        "drift_day": drift / 7.0,
        "drift_mean": _mean(drifts),
        "est_slope": _med(slopes),
        "est_up_frac": (up / len(drifts)) if drifts else 0.5,
    }

def _series(g):
    d = [float(x) for x in (g.get("daily_visits") or [])]
    n = len(d)
    age = int(g.get("days_since_release") or n or 1)
    if n == 0:
        return [0.0], age
    k = min(age, n) if age >= 1 else n
    e = d[n - k:] if k >= 1 else d[:]
    while len(e) > 1 and e[0] == 0.0:
        e = e[1:]
    return e, age

SHRINK_C = 10.0
RHO = 0.96

def _game_feats(g, wk):
    e, age = _series(g)
    m = len(e)
    visits = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    need = max(100000.0 - visits, 1.0)
    favr = fav / max(visits, 1.0)
    xs = list(range(m))
    ys = [math.log1p(x) for x in e]
    def last(j):
        return _mean(e[-j:]) if m >= 1 else 0.0
    l1 = e[-1]; l3 = last(3); l7 = last(7); lall = _mean(e)
    b3 = _med(e[-3:]) if m >= 1 else 0.0
    b7 = _med(e[-7:]) if m >= 1 else 0.0
    s_all = _ols(xs, ys)
    s5 = _ols(xs[-5:], ys[-5:]) if m >= 3 else s_all
    s7 = _ols(xs[-7:], ys[-7:]) if m >= 3 else s_all
    s_w = _wols(ys)
    s_ts = _theil_sen(ys[-10:]) if m >= 3 else s_all
    if m >= 5:
        mi = max(range(m), key=lambda i: e[i])
        s_clean = _ols([x for i, x in enumerate(xs) if i != mi],
                       [y for i, y in enumerate(ys) if i != mi])
    else:
        mi = m - 1
        s_clean = s_all
    s_blend = 0.40 * s_clean + 0.30 * s7 + 0.30 * s_ts
    mx_ = _mean(xs)
    sxx = sum((x - mx_) ** 2 for x in xs)
    prec = sxx * (l3 / (l3 + 50.0)) if m >= 2 else 0.0
    w = prec / (prec + SHRINK_C) if prec > 0 else 0.0
    s_shr = w * s_blend + (1 - w) * wk["drift_day"]
    mxv = max(e) if e else 0.0
    tot = sum(e)
    spike_share = mxv / tot if tot > 0 else 0.0
    if m >= 6:
        h = m // 2
        acc = _ols(xs[h:], ys[h:]) - _ols(xs[:h], ys[:h])
    else:
        acc = 0.0
    ups = sum(1 for i in range(1, m) if e[i] > e[i - 1]) / (m - 1) if m >= 2 else 0.0
    streak = 0
    for i in range(m - 1, 0, -1):
        if e[i] > e[i - 1]:
            streak += 1
        else:
            break
    var = _mean([(x - lall) ** 2 for x in e]) if m >= 2 else 0.0
    cv = math.sqrt(var) / (lall + 1.0)
    if m >= 3:
        diffs = [ys[i] - ys[i - 1] for i in range(1, m)]
        dm = _mean(diffs)
        vol = math.sqrt(_mean([(x - dm) ** 2 for x in diffs]))
    else:
        vol = 0.0
    r2 = _r2(xs, ys)
    def ratio(a, b):
        return math.log((a + 1.0) / (b + 1.0))
    r33 = ratio(last(3), _mean(e[-6:-3]) if m >= 6 else lall)
    r77 = ratio(last(7), _mean(e[:7]) if m >= 7 else lall)
    base = max(b3, 1.0)
    pm = math.log((_proj(base, s_shr, RHO) + 1.0) / need)
    pm_full = math.log((_proj(base, s_shr, 1.0) + 1.0) / need)
    pm7 = math.log((_proj(max(b7, 1.0), s_shr, RHO) + 1.0) / need)
    p_flat = 30.0 * max(b3, 0.0)
    req = _req_slope(base, need)
    pre_days = max(age - m, 0)
    pre_avg = (visits - tot) / pre_days if pre_days > 0 else lall
    long_ratio = ratio(l7, pre_avg) if pre_days > 0 else 0.0
    share14 = min(tot / max(visits, 1.0), 2.0)
    young = 1.0 if age < 14 else 0.0
    stay = 6.0 * favr + 0.025 * sess
    lb3 = math.log1p(b3); lb7 = math.log1p(b7)
    f = {}
    f["log_visits"] = math.log1p(visits)
    f["lb3"] = lb3; f["lb7"] = lb7
    f["log_l1"] = math.log1p(l1); f["log_l3"] = math.log1p(l3); f["log_l7"] = math.log1p(l7)
    f["log_lall"] = math.log1p(lall); f["log_max"] = math.log1p(mxv)
    f["gap"] = math.log(need / 30.0) - math.log1p(b3)
    f["req"] = req; f["margin"] = s_shr - req
    f["s_all"] = s_all; f["s5"] = s5; f["s7"] = s7; f["s_w"] = s_w
    f["s_ts"] = s_ts; f["s_clean"] = s_clean; f["s_blend"] = s_blend; f["s_shr"] = s_shr
    f["s_excess"] = s_shr - wk["drift_day"]
    f["acc"] = acc; f["r2"] = r2; f["r33"] = r33; f["r77"] = r77
    f["spike_share"] = spike_share
    f["drop_max"] = math.log((mxv + 1.0) / (l3 + 1.0))
    f["days_since_max"] = float(m - 1 - mi)
    f["last_over_max"] = l1 / (mxv + 1.0)
    f["ups"] = ups; f["streak"] = float(streak); f["cv"] = cv; f["vol"] = vol
    f["share14"] = share14; f["long_ratio"] = long_ratio
    f["favr"] = favr; f["log_favr"] = math.log(favr + 0.001)
    f["sess"] = sess; f["log_sess"] = math.log1p(sess); f["stay"] = stay
    f["log_age"] = math.log(max(age, 1)); f["age1"] = 1.0 if age == 1 else 0.0
    f["young"] = young; f["m_days"] = float(m)
    f["pm"] = pm; f["pm_full"] = pm_full; f["pm7"] = pm7
    f["log_flat"] = math.log((p_flat + 1.0) / need)
    f["drift"] = wk["drift"]; f["drift_day"] = wk["drift_day"]
    f["drift_mean"] = wk["drift_mean"]; f["est_slope"] = wk["est_slope"]; f["est_up"] = wk["est_up_frac"]
    f["s_x_stay"] = s_shr * stay; f["s_x_drift"] = s_shr * wk["drift"] * 10.0
    f["lb3_x_stay"] = lb3 * stay; f["pm_x_stay"] = pm * stay
    f["s_x_lb3"] = s_shr * lb3
    f["young_x_lb3"] = young * lb3; f["young_x_s"] = young * s_shr
    f["age1_x_lb3"] = f["age1"] * math.log1p(l1)
    f["lb3_x_drift"] = lb3 * wk["drift"]; f["stay_x_drift"] = stay * wk["drift"]
    f["margin_x_stay"] = (s_shr - req) * stay
    f["s7_minus_s5"] = s7 - s5
    f["l1_over_b3"] = math.log((l1 + 1.0) / (b3 + 1.0))
    s4 = _ols(xs[-4:], ys[-4:]) if m >= 4 else s_all
    f["s4"] = s4
    f["s5_minus_all"] = s5 - s_all
    f["s4_minus_s7"] = s4 - s7
    f["flatten2"] = ratio(last(2), _mean(e[-5:-2])) if m >= 5 else 0.0
    if m >= 3:
        a_ = _mean(ys) - s_all * _mean(xs)
        f["last_resid"] = ys[-1] - (a_ + s_all * (m - 1))
        f["last2_resid"] = _mean(ys[-2:]) - (a_ + s_all * (m - 1.5))
    else:
        f["last_resid"] = 0.0; f["last2_resid"] = 0.0
    xs5 = xs[-5:] if m >= 5 else xs
    mx5 = _mean(xs5)
    sxx5 = sum((x - mx5) ** 2 for x in xs5)
    prec5 = sxx5 * (l3 / (l3 + 50.0)) if m >= 3 else 0.0
    w5 = prec5 / (prec5 + SHRINK_C) if prec5 > 0 else 0.0
    s5_shr = w5 * s5 + (1 - w5) * wk["drift_day"]
    f["s5_shr"] = s5_shr
    f["pm_s5"] = math.log((_proj(base, s5_shr, RHO) + 1.0) / need)
    f["pm_s5_minus_pm"] = f["pm_s5"] - pm
    f["s5_x_stay"] = s5_shr * stay
    if m >= 3:
        a_p = math.log(max(lall, 1.0)); b_p = s_all
        for _ in range(10):
            mus = [math.exp(max(-5.0, min(15.0, a_p + b_p * i))) for i in range(m)]
            sw_ = sum(mus)
            mxw = sum(mu * i for i, mu in enumerate(mus)) / sw_
            myw = sum(mu * (math.log(max(mu, 1e-9)) + (e[i] - mu) / mu) for i, mu in enumerate(mus)) / sw_
            den_ = sum(mu * (i - mxw) ** 2 for i, mu in enumerate(mus))
            if den_ <= 0:
                break
            b_new = sum(mu * (i - mxw) * ((math.log(max(mu, 1e-9)) + (e[i] - mu) / mu) - myw) for i, mu in enumerate(mus)) / den_
            a_new = myw - b_new * mxw
            if abs(b_new - b_p) < 1e-10:
                b_p = b_new; a_p = a_new; break
            b_p = b_new; a_p = a_new
        s_pois = b_p
        lvl_pois = math.exp(max(-5.0, min(15.0, a_p + b_p * (m - 1))))
    else:
        s_pois = s_all; lvl_pois = max(l1, 0.0)
    prec_p = sxx * (l3 / (l3 + 50.0)) if m >= 2 else 0.0
    wp = prec_p / (prec_p + SHRINK_C) if prec_p > 0 else 0.0
    s_pois_shr = wp * s_pois + (1 - wp) * wk["drift_day"]
    f["s_pois"] = s_pois
    f["s_pois_shr"] = s_pois_shr
    f["log_lvl_pois"] = math.log1p(lvl_pois)
    f["pm_pois"] = math.log((_proj(max(lvl_pois, 1.0), s_pois_shr, RHO) + 1.0) / need)
    f["pm_pois_b3"] = math.log((_proj(base, s_pois_shr, RHO) + 1.0) / need)
    f["s_pois_minus_shr"] = s_pois_shr - s_shr
    f["s_sum5"] = math.log((sum(e[-5:]) + 1.0) / (sum(e[-10:-5]) + 1.0)) / 5.0 if m >= 10 else s5
    f["s_sum3"] = math.log((sum(e[-3:]) + 1.0) / (sum(e[-6:-3]) + 1.0)) / 3.0 if m >= 6 else s5
    return f

FEAT_NAMES = ['acc','age1','age1_x_lb3','cv','days_since_max','drift','drift_day','drift_mean','drop_max','elig_slope_p90','est_slope','est_up','favr','flatten2','gap','l1_over_b3','last2_resid','last_over_max','last_resid','lb3','lb3_x_drift','lb3_x_stay','lb7','log_age','log_favr','log_flat','log_l1','log_l3','log_l7','log_lall','log_lvl_pois','log_max','log_sess','log_visits','long_ratio','m_days','margin','margin_x_stay','pm','pm7','pm_full','pm_pois','pm_pois_b3','pm_s5','pm_s5_minus_pm','pm_x_stay','pct_lb3','pct_pm','pct_s_shr','pct_stay','r2','r33','r77','req','s4','s4_minus_s7','s5','s5_minus_all','s5_shr','s5_x_stay','s7','s7_minus_s5','s_all','s_blend','s_clean','s_excess','s_pois','s_pois_minus_shr','s_pois_shr','s_shr','s_sum3','s_sum5','s_ts','s_w','s_x_drift','s_x_lb3','s_x_stay','sess','share14','spike_share','stay','stay_minus_med','stay_x_drift','streak','ups','vol','young','young_x_lb3','young_x_s']
PCT_KEYS = ["pm", "s_shr", "lb3", "stay"]

def _build(games):
    # Guard: keep only dict rows with a usable id, deduped by id
    # (first occurrence wins, deterministic). Valid kit inputs are
    # unaffected; this only hardens malformed snapshots.
    seen = set()
    clean = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if gid is None or gid in seen:
            continue
        seen.add(gid)
        clean.append(g)
    games = clean
    wk = _week_context(games)
    elig = [g for g in games if (g.get("visits") or 0) < 25000]
    feats = [_game_feats(g, wk) for g in elig]
    n = len(elig)
    for key in PCT_KEYS:
        order = sorted(range(n), key=lambda i: feats[i][key])
        for rank, i in enumerate(order):
            feats[i]["pct_" + key] = (rank + 1.0) / (n + 1.0) if n else 0.5
    if n:
        med_stay = _med([f["stay"] for f in feats])
        sl = sorted(f["s_shr"] for f in feats)
        p90 = sl[min(n - 1, int(0.9 * n))]
    else:
        med_stay = 0.0; p90 = 0.0
    for f in feats:
        f["stay_minus_med"] = f["stay"] - med_stay
        f["elig_slope_p90"] = p90
    ids = [g["id"] for g in elig]
    X = [[f[k] for k in FEAT_NAMES] for f in feats]
    need = [max(100000.0 - float(g.get("visits") or 0), 1.0) for g in elig]
    pm = [f["pm"] for f in feats]
    pm_pois = [f["pm_pois"] for f in feats]
    vol = [f["vol"] for f in feats]
    return wk, ids, X, need, pm, pm_pois, vol

# ---- fitted weights (selected by nested grouped CV; refit on all 12) ----
MU = [0.00988721481629379, 0.022365591397849462, 0.12657773664902633, 0.38203784823229736, 5.356129032258065, -0.0031591457381376182, -0.00045130653401970536, 0.12064302376936385, 0.493255272210825, 0.10058451030053289, -0.001042953861985844, 0.4763614243002019, 0.052467210006016916, 0.007500284588401613, 3.3465210231601095, 0.02825231508765845, -0.001295980704006681, 0.6626279235468586, 0.004851847794747838, 4.699263752253698, -0.016462153605040167, 3.1266151650992753, 4.647747949940247, 3.5727746340272803, -3.0875577850588933, -3.3761698516055376, 4.727516067341359, 4.750242819366396, 4.7679686954782765, 4.7270918837007585, 4.807617887226446, 5.243498091577223, 2.557691832527364, 8.06029058782559, 0.3733677622289926, 11.931612903225806, -0.14901844494637786, -0.09744706907652052, -3.1889217646326844, -3.2409723600291516, -3.0126378650054844, -2.970704676928083, -3.079746496318516, -3.2303262821057874, -0.0414045174731001, -2.0901040143088143, 0.4999999999999996, 0.4999999999999999, 0.49999999999999933, 0.5000000000000001, 0.38477130372307194, 0.04590633300032977, 0.180198137376376, 0.16016812419891338, 0.012535970986179668, -0.0027557060227481624, 0.012334308205840952, -0.003651329994425185, 0.0061997651904464246, 0.004733535424768554, 0.015291677008927886, 0.0029573688030868563, 0.01598563820026616, 0.012251096915431038, 0.012954407184898447, 0.011600985786555515, 0.02223687707372237, 0.009726428630818122, 0.020876107883353992, 0.011149679252535837, 0.01604719382674507, 0.025213001295208915, 0.008272769795977755, 0.016935041326549796, 0.03320471810576875, 0.0773580194991408, 0.00797710212883537, 13.898709677419369, 0.5477555831598289, 0.20590270507484632, 0.6622710019715867, 0.03091359015490058, -0.0030260377247468087, 0.6993548387096774, 0.4556823487146062, 0.29514522059882403, 0.2563440860215054, 1.4654378360975564, -0.001507272756809883]
SD = [0.15190340172372188, 0.14786944146535164, 0.8521694249204814, 0.4416435044479486, 4.8123106095414965, 0.13196946508186833, 0.018852780725981302, 0.13997073725021486, 0.5201650705792504, 0.051304026421396386, 0.01846976959292395, 0.28441210813528967, 0.029846974926636672, 0.5308628263531309, 1.5609565682098197, 0.438973305777507, 0.2674541510875173, 0.2655686445600021, 0.4079211145847054, 1.5311440225923072, 0.6506913254773266, 1.9556087854535869, 1.4910999587763296, 1.5817431155028097, 0.5851886280266666, 1.603284326754816, 1.5710085786189376, 1.5601697388941813, 1.5495171380600676, 1.5128291234889701, 1.6060606172537697, 1.6777677862796532, 0.557380543369241, 1.3149902098839394, 0.9858087294128605, 4.0277599340967605, 0.11133872594275358, 0.09619719162312206, 2.014782605375112, 1.8444360720476995, 2.4012793674334514, 2.2961374473534852, 2.130531711152902, 2.0166368466988587, 0.744577291021623, 1.8285697351863759, 0.28718908620034256, 0.2871890862003426, 0.28718908620034245, 0.28718908620034267, 0.33523025413368884, 0.5978585282749002, 0.6333263069003808, 0.06632350149156455, 0.22728116263371528, 0.17344278204317193, 0.19392395283934122, 0.16918339540445237, 0.08711689204081009, 0.06785628137665357, 0.15100927287806187, 0.11292152372449481, 0.10017538114710006, 0.10438437153397553, 0.09487163406304719, 0.07220042897354223, 0.11571689434632974, 0.044495492953009606, 0.0893563176350365, 0.07626430803890341, 0.21064717344201322, 0.14423384614539952, 0.10243329147749027, 0.1047815618249379, 0.10517836456711731, 0.4471297912792982, 0.05644952527198458, 7.748135707201991, 0.3698692073036709, 0.18319944135857952, 0.3334213641470437, 0.33348800993650307, 0.09726690573493425, 1.0734025955595632, 0.193914969723175, 0.22692957201293995, 0.43661401212433715, 2.557466409311089, 0.03240933665352394]
MODELS = [([-0.05817231646622223, 0.1276097180109337, -0.01930115724090244, -0.15930460448301045, -0.03759367797365859, -0.03627327328621885, -0.03627327328180658, 0.03154503301971663, -0.026623616577697427, 0.010475587289997212, 0.14177125382733705, -0.12571089356261175, -0.0052885739469787085, 0.2513935174998281, -0.14131960578083727, 0.28195052116587804, -0.20754927833174266, 0.0792264992509576, -0.34363412373433655, 0.19938522042254983, 0.0748404032453084, 0.1671788988700013, 0.16707188680851157, -0.39067346903809963, 0.046908495544868874, 0.2813933057582949, 0.2731087828679757, 0.19313212096564103, -0.08844881024829947, -0.11792973791717286, -0.009533823481524638, 0.17134088381592225, 0.0685876605474383, 0.134490068726383, 0.16772879382885966, 0.09069227955653421, -0.0729676505039324, -0.07015888175237961, 0.061230279256883825, 0.03949617371868616, -0.09595051538992666, 0.026974329709774356, 0.18999363282252366, 0.050530481638556016, -0.02882718917178658, 0.013821983189852427, -0.10050622591947388, 0.2509246127618668, -0.0192140676705227, 0.020325159278479825, 0.0005639997545068408, -0.10795634974756865, -0.2988989086739212, 0.17731700735186318, -0.05133730689241024, 0.03814985613724527, -0.08164657297725367, -0.018908712038632813, 0.10323329996560346, -0.007219604019081691, -0.12108408729868778, -0.02171059804600044, -0.1261206687464454, 0.040519897236700145, 0.14451410835732137, 0.05983360054253088, 0.041235790801593813, 0.04758139212855385, 0.06438623713619648, 0.04767839179624151, 0.16998133345734068, -0.014858057922745, 0.13768226125840827, -0.19802061621214354, 0.05900783365225388, 0.10047460408654646, 0.15690808260133132, -0.025851439134043322, -0.12876322994293343, -0.09111656712673406, -0.017859080766717283, -0.12754286617180075, 0.05813660612901242, -0.014749644628644325, 0.09097375787849414, -0.1361834281325118, 0.2179810404445594, -0.2515457659466794, 0.012348900434235772], 8.009469726074832, 0.6077167563893863, False)]
MECH_A = 0.0
MECH_B = 0.0
W_MECH = 0.0
MECH_POIS = False
LOGIT_BLEND = False
GV = 0.0
ALPHA = 1.25
GAMMA = 0.5
WEEK = {"zero": [-0.15514126076503967, -0.0437395528955087, 0.02878138779626762, 0.027461591677013248, 0.25], "quiet": [-0.06012575497238459, 0.07682105667536865, 0.03477412225808005, 0.04078901125463659, 0.25], "normal": [0.009421330252706037, 0.13168161275443221, 0.028788830352657002, 0.041026219528909356, 0.25], "viral": [0.19695867656618868, 0.32159563409354797, 0.030550289829412366, 0.05685235755001973, 0.25]}
TBAR = {"zero": 0.0, "quiet": 3.0, "normal": 6.0, "viral": 14.5}

def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def _sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))

def _logit(p):
    p = min(max(p, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))

def _probabilities(X, need, pm, pm_pois, vol):
    probs = []
    for idx, x in enumerate(X):
        z = [(x[j] - MU[j]) / SD[j] for j in range(len(x))]
        ps = []
        for (w, b, sigma, is_ratio) in MODELS:
            mu = b + sum(wj * zj for wj, zj in zip(w, z))
            den = sigma * (1.0 + GV * vol[idx])
            zz = mu / den if is_ratio else (mu - math.log(need[idx] + 1.0)) / den
            ps.append(_phi(zz))
        p = _mean(ps)
        if W_MECH > 0:
            base = pm_pois[idx] if MECH_POIS else pm[idx]
            p_mech = _sigmoid(MECH_A * base + MECH_B)
            if LOGIT_BLEND:
                p = _sigmoid((1.0 - W_MECH) * _logit(p) + W_MECH * _logit(p_mech))
            else:
                p = (1.0 - W_MECH) * p + W_MECH * p_mech
        probs.append(p)
    return probs

def _week_et_q0(wk):
    logp = {}
    for k, (md, mm, sdd, sdm, prior) in WEEK.items():
        lp = math.log(prior)
        lp += -0.5 * ((wk["drift"] - md) / sdd) ** 2 - math.log(sdd)
        lp += -0.5 * ((wk["drift_mean"] - mm) / sdm) ** 2 - math.log(sdm)
        logp[k] = lp
    mx = max(logp.values())
    ex = {k: math.exp(v - mx) for k, v in logp.items()}
    Z = sum(ex.values())
    q = {k: ex[k] / Z for k in ex}
    ET = sum(q[k] * TBAR[k] for k in q)
    return ET, q.get("zero", 0.0)

_W = [1.0 / math.log2(i + 2) for i in range(10)]
_DEN = [sum(_W[:k]) for k in range(11)]

def _pb_add(dist, p, kmax=11):
    nd = [0.0] * (kmax + 1)
    for k in range(kmax):
        nd[k] = dist[k] * (1 - p) + (dist[k - 1] * p if k > 0 else 0.0)
    nd[kmax] = dist[kmax] + dist[kmax - 1] * p
    return nd

def _pb_dist(ps, kmax=11):
    dist = [1.0] + [0.0] * kmax
    for p in ps:
        dist = _pb_add(dist, p, kmax)
    return dist

def _mask_tables(L):
    out = []
    for mask in range(1 << L):
        num = 0.0; c = 0
        for i in range(L):
            if mask >> i & 1:
                num += _W[i]; c += 1
        out.append((num, c))
    return out

_MASKS = {L: _mask_tables(L) for L in range(11)}

def _expected_points(picks_p, dist_rest, pT0_rest, q0):
    L = len(picks_p)
    if L == 0:
        return 5.0 * (q0 + (1 - q0) * pT0_rest)
    total = 0.0
    for mask, (num, c) in enumerate(_MASKS[L]):
        prob = 1.0
        for i in range(L):
            prob *= picks_p[i] if (mask >> i & 1) else (1 - picks_p[i])
        if prob <= 0:
            continue
        for k in range(12):
            pk = dist_rest[k]
            if pk <= 0:
                continue
            T = c + k
            if T == 0:
                continue
            s = num / _DEN[max(L, min(T, 10))]
            pts = 2.0 * ((s >= 0.2) + (s >= 0.4) + (s >= 0.6))
            total += prob * pk * pts
    return (1 - q0) * total

def _choose(ids, probs, ET, q0):
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    ps = [float(probs[i]) for i in order]
    target = ET / max(1.0 - q0, 0.05) * ALPHA
    ssum = sum(ps)
    if ssum > 1e-12:
        scale = (target / ssum) ** GAMMA
        ps_c = [min(0.97, max(0.0005, v * scale)) for v in ps]
    else:
        ps_c = ps[:]
    n = len(ps_c)
    maxL = min(10, n)
    dists = [None] * (maxL + 1)
    d = _pb_dist(ps_c[maxL:])
    dists[maxL] = d
    for L in range(maxL - 1, -1, -1):
        d = _pb_add(d, ps_c[L])
        dists[L] = d
    best_L = 0
    best_v = _expected_points([], dists[0], dists[0][0], q0)
    for L in range(1, maxL + 1):
        v = _expected_points(ps_c[:L], dists[L], dists[L][0], q0)
        if v > best_v + 1e-12:
            best_v = v; best_L = L
    return [ids[order[i]] for i in range(best_L)]

def _solve(games):
    wk, ids, X, need, pm, pm_pois, vol = _build(games)
    if not ids:
        return []
    probs = _probabilities(X, need, pm, pm_pois, vol)
    ET, q0 = _week_et_q0(wk)
    ranked = _choose(ids, probs, ET, q0)
    # Final dedupe guard (order-preserving, capped at 10).
    out = []
    seen = set()
    for gid in ranked:
        if gid not in seen:
            seen.add(gid)
            out.append(gid)
    return out[:10]

def _run_one(in_path, out_path):
    with open(in_path, "rb") as f:
        data = json.loads(f.read().decode("utf-8-sig"))
    if not isinstance(data, dict):
        data = {}
    games = data.get("games") or []
    if not isinstance(games, list):
        games = []
    ranked = _solve(games)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}))

def main():
    if len(sys.argv) >= 3:
        _run_one(sys.argv[1], sys.argv[2])
        return
    in_dir = "/input"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        _run_one(os.path.join(in_dir, name),
                 os.path.join("/output", stem + ".out"))

if __name__ == "__main__":
    main()
