"""First-visible-change latency per flip for any goggle, NTSC or PAL, from latency.py's signals.npz.

Same method as the G3 panel-timing analysis used for the earlier sets (measure.py / heldout.py):
the 10% crossings of the other flips in a clip give the panel's refresh clock and the monitor's
refresh clock, each flip is assigned the first panel refresh at or after (monitor change - 5 ms),
and the first refresh at or after the monitor change that shows at least 3% of the full
brightness change counts. Latency = that refresh's time minus the monitor's change.

What is generalised
  * period: camera frames per panel refresh (16 for NTSC, 19.18 for PAL); the clock fit refines it.
  * kind 'strobe' (G3, HDZero): the panel lights the row in `pulses` flashes per refresh. A refresh
    is read over three quarters of a refresh, which is a whole number of flashes, against the
    black and white levels averaged over whole flashes. For NTSC that is exactly the earlier
    12-frame reading against the plain means.
  * kind 'gap' (HDO2, Orqa): the row is lit all the time except for a dark strip that passes
    just before the new picture is drawn. A refresh is read over the lit part after the strip,
    against the lit black and white levels (frames in the strip left out).
  * For timing a single frame, it is compared with the frame a whole number of flashes (or
    refreshes) earlier, before the change, interpolated when that is not a whole number of
    camera frames (PAL).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latency import change_time  # noqa: E402

RATE = 960000 / 1001
DT = 1000 / RATE
LEVEL = 0.10          # crossing level for the two clocks
THRESH = 0.03         # share of the full change that counts as visible
GUARD_S = 0.3         # flips this close to a clip edge are left out (as before)
SHARE = 0.75          # part of a refresh that is read (strobing panels: three of four flashes)
GAP_SHARE = 0.625     # the same for panels with a dark strip: the lit part well clear of the strip


def robust(t, x):
    """Straight line through (t, x) with outliers down-weighted (from the earlier analysis)."""
    A = np.c_[np.ones(len(t)), t - t.mean()]
    p = np.linalg.lstsq(A, x, rcond=None)[0]
    for _ in range(10):
        r = x - A @ p
        sc = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        w = np.minimum(1, 1.5 * sc / (np.abs(r) + 1e-12)) ** .5
        p = np.linalg.lstsq(w[:, None] * A, x * w, rcond=None)[0]
    return A @ p, p


def iso(x, y):
    order = np.argsort(x)
    h = []
    for a, b in zip(x[order], y[order]):
        h.append([a, a, b, 1])
        while len(h) > 1 and h[-2][2] * h[-1][3] >= h[-1][2] * h[-2][3]:
            p2 = h.pop()
            p = h.pop()
            h.append([p[0], p2[1], p[2] + p2[2], p[3] + p2[3]])
    return np.array([[a, b, s / n, n] for a, b, s, n in h])


def threshold(x, y, level):
    fit = iso(x, y)
    k = np.searchsorted(fit[:, 2], level)
    if not 0 < k < len(fit):
        return float('nan')
    a, b = fit[k - 1], fit[k]
    return float(np.interp(level, [a[2], b[2]], [a[1], b[0]]))


def winmean(c, start, length):
    """Mean of a trace over [start, start + length) in frames, with part frames at the ends.
    c: cumulative sum of the trace with a leading 0 (frame j covers [j, j + 1))."""
    j = np.arange(len(c))
    return (np.interp(start + length, j, c) - np.interp(start, j, c)) / length


def load(p: Path, period: float, kind: str, pulses: int = 4) -> dict:
    S = np.load(p / 'signals.npz')
    rows = {int(r['event']): r for r in csv.DictReader(open(p / 'events.csv'))}
    summ = json.loads((p / 'summary.json').read_text())
    assert abs(float(S['fps']) - RATE) < 1e-6 and float(S['level']) == LEVEL
    ev = S['event']
    G, M = S['goggle'].astype(float), S['monitor'].astype(float)
    gf, mf = S['goggle_first_frame'].astype(float), S['monitor_first_frame'].astype(float)
    mp, ms, mq, gp, gs, gq = [tuple(int(v) for v in w) for w in S['windows']]
    n, L = G.shape
    col = lambda k: np.array([float(rows[int(e)][k] or 'nan') for e in ev])
    flip = col('flip_frame')

    # ---- monitor
    a, b = M[:, mp[0]:mp[1]].mean(1), M[:, mq[0]:mq[1]].mean(1)
    X = (M - a[:, None]) / (b - a)[:, None]
    lo_ = max(0, ms[0] - 4)
    tma = mf + lo_ + (1 - np.clip(X[:, lo_:ms[1]], 0, 1)).sum(1)   # the change to a fraction of a frame, for counting monitor refreshes
    per_m = summ.get('monitor_flicker_frames')
    tm, noise_m = np.full(n, np.nan), np.full(n, np.inf)
    for i in range(n):
        t, _, nz = change_time(M[i].copy(), mp, mq, ms, LEVEL, per_m, 4)
        noise_m[i] = nz
        if t is not None:
            tm[i] = mf[i] + t

    # ---- goggle: black and white levels of each flip
    ps = period / pulses if kind == 'strobe' else period      # the panel's light repeats with this period
    C = np.concatenate([np.zeros((n, 1)), np.cumsum(G, axis=1)], axis=1)
    if kind == 'strobe':
        npre, npost = int((gp[1] - gp[0]) // ps), int((gq[1] - gq[0]) // ps)     # whole flashes that fit
        lo = np.array([winmean(C[i], gp[1] - npre * ps, npre * ps) for i in range(n)])
        hi = np.array([winmean(C[i], gq[0], npost * ps) for i in range(n)])
    else:
        def lit(v):
            top = np.percentile(v, 80)
            return float(np.median(v[v > 0.88 * top]))
        lo = np.array([lit(G[i, gp[0]:gp[1]]) for i in range(n)])
        hi = np.array([lit(G[i, gq[0]:gq[1]]) for i in range(n)])
    swing = hi - lo

    # ---- goggle: each frame against the same point of the light cycle before the change
    idx = np.arange(L, dtype=float)
    base = np.full((n, L), np.nan)
    for t in range(gp[0] + int(np.ceil(ps)), L):
        ms_ = np.arange(1, int((t - gp[0]) // ps) + 1)
        src = t - ms_ * ps
        ms_, src = ms_[src <= gp[1] - 1], src[src <= gp[1] - 1]
        if not len(ms_):
            continue
        off = np.abs(src - np.round(src))
        use = off <= max(0.11, off.min() + 1e-9)
        vals = np.stack([np.array([np.interp(s, idx, G[i]) for s in src[use]]) for i in range(n)])
        base[:, t] = vals.mean(1)
    x = (G - base) / swing[:, None]
    hold = int(round(ps)) if kind == 'strobe' else 4
    tg = np.full(n, np.nan)
    pre_x = x[:, gp[0] + int(np.ceil(ps)):gp[1]]
    noise_g = np.nanpercentile(np.abs(pre_x), 80, axis=1) if pre_x.shape[1] else np.zeros(n)
    for i in range(n):
        for t in range(max(gs[0], 1), min(gs[1], L - hold)):
            if x[i, t] >= LEVEL and x[i, t:t + hold].mean() >= LEVEL:
                frac = (LEVEL - x[i, t - 1]) / (x[i, t] - x[i, t - 1]) if x[i, t - 1] < LEVEL else 1.0
                tg[i] = gf[i] + t - 1 + frac
                break
    return dict(clip=p.name, n=n, ev=ev, flip=flip, t=flip / RATE, G=G, C=C, gf=gf, x=x, lo=lo, hi=hi, swing=swing,
                tma=tma, tm=tm, tg=tg, noise_m=noise_m, noise_g=noise_g, period=period, kind=kind, ps=ps,
                windows=(mp, ms, mq, gp, gs, gq), stock_tg=col('goggle_frame'), stock_tm=col('monitor_frame'),
                stock_used=col('used'), gy=col('goggle_y'), my=col('monitor_y'), gpx=col('goggle_pixels'),
                drift=np.maximum(col('goggle_drift_x'), col('goggle_drift_y')))


def measure(d: dict, scale: float = 1.0, kmax: int = 5) -> dict:
    """scale: how much larger the true black-to-white swing is than the recorded one (clipping)."""
    P, n, L = d['period'], d['n'], d['G'].shape[1]
    good = (np.isfinite(d['tm']) & np.isfinite(d['tg']) & (d['noise_m'] < LEVEL / 2) & (d['noise_g'] < LEVEL / 2)
            & (d['tg'] > d['tm']))
    width = (SHARE if d['kind'] == 'strobe' else GAP_SHARE) * P
    gp, gq = d['windows'][3], d['windows'][5]
    out = dict(x=np.full(n, np.nan), mt=np.full(n, np.nan), gt=np.full(n, np.nan), lat=np.full(n, np.nan),
               resp=np.full((n, kmax + 1), np.nan), first=np.full(n, -1), good=good, pp=np.full(n, np.nan), pm=np.full(n, np.nan))
    k = np.r_[0, np.cumsum(np.rint(np.diff(d['tma']) / 4).astype(int))]
    for i in range(n):
        other = good & (np.arange(n) != i)
        if other.sum() < 12:
            continue
        _, mon = robust(k[other], d['tm'][other])
        mt = mon[0] + mon[1] * (k[i] - k[other].mean())
        a = d['tg'][other]
        origin = np.angle(np.mean(np.exp(2j * np.pi * a / P))) * P / (2 * np.pi)
        grid = np.round((a - origin) / P)
        _, pan = robust(grid, a)
        gk = np.ceil((mt - 5 / DT - pan[0]) / pan[1] + grid.mean())
        gt = pan[0] + pan[1] * (gk - grid.mean())
        out['x'][i], out['mt'][i], out['gt'][i], out['pp'][i], out['pm'][i] = (gt - mt) * DT, mt, gt, pan[1], mon[1]
        for j in range(-1, kmax):
            s = np.ceil(gt + j * pan[1] - .25) - d['gf'][i] + (1 if d['kind'] == 'strobe' else 2)
            if s < 0 or s + width > L:
                continue
            c = d['C'][i]
            if d['kind'] == 'strobe':
                r = (winmean(c, s, width) - d['lo'][i]) / d['swing'][i]
            else:
                # the same stretch of the refresh before the change and after it is complete
                b0 = s - P * np.arange(1, 9)
                b0 = b0[(b0 >= 0) & (b0 + width <= gp[1])]
                f0 = s + P * np.arange(1, 9)
                f0 = f0[(f0 >= gq[0]) & (f0 + width <= L)]
                lo = np.mean([winmean(c, v, width) for v in b0]) if len(b0) else d['lo'][i]
                hi = np.mean([winmean(c, v, width) for v in f0]) if len(f0) else d['hi'][i]
                r = (winmean(c, s, width) - lo) / (hi - lo)
            out['resp'][i, j + 1] = r / scale
        delays = out['x'][i] + pan[1] * DT * np.arange(kmax)
        hit = (delays >= 0) & (out['resp'][i, 1:] >= THRESH)
        if hit.any():
            out['first'][i] = int(hit.argmax())
            out['lat'][i] = delays[out['first'][i]]
    return out
