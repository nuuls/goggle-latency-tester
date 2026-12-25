"""True white/black ratio of the dark-strip goggles from frames the strip partly covers (white stays under the camera's limit there).
Three estimates: plain ratio, ratio above the strip's darkest frame, and the slope of white vs black across coverage (immune to a constant offset).
k_slope is the value for `kappa` in sets.py, unless it scatters a lot from clip to clip.

  uv run scripts/kappa2.py RUN [LIMIT]     # LIMIT: brightness (0..1) above which a frame counts as clipped, default 0.7
"""
import numpy as np
import generic as g
from sets import OUT, RUNS, args, pick
np.set_printoptions(linewidth=250, suppress=True)
argv = args('RUN [LIMIT]', 1)
SETS, root = pick(RUNS, argv[0]), OUT / argv[0] / 'reference'
LIMIT = float(argv[1]) if len(argv) > 1 else 0.7
res = {}
for S in SETS:
    if S['kind'] != 'gap':
        continue
    P = S['period']
    shifts = [m * P for m in range(4, 10) if abs(m * P - round(m * P)) < 0.12]
    allk = []
    for c in S['clips']:
        d = g.load(root / c, P, 'gap')
        mp, ms, mq, gp, gs, gq = d['windows']
        G = d['G']; L = G.shape[1]
        B, Wv, I = [], [], []
        for i in range(d['n']):
            if not (np.isfinite(d['lo'][i]) and np.isfinite(d['hi'][i])):
                continue
            for t in range(0, gp[1]):
                for sh in shifts:
                    u = int(round(t + sh))
                    if gq[0] <= u < L and G[i, u] < LIMIT:
                        B.append(G[i, t] / d['lo'][i]); Wv.append(G[i, u] / d['lo'][i]); I.append(i)
        B, Wv, I = np.array(B), np.array(Wv), np.array(I)
        part = (B > 0.15) & (B < 0.85)
        gm = np.array([min(G[i, :gp[1]].min(), G[i, gq[0]:].min()) for i in range(d['n'])]) / d['lo']
        plain = np.median(Wv[part] / B[part])
        sub = np.median((Wv[part] - gm[I[part]]) / (B[part] - gm[I[part]]))
        # slope of white on black over every coverage (errors in both: fit both ways and take the geometric mean)
        x, y = B, Wv
        ok = (x < 0.9)
        a1 = np.polyfit(x[ok], y[ok], 1); a2 = np.polyfit(y[ok], x[ok], 1)
        slope = np.sqrt(a1[0] / a2[0]); icpt = np.mean(y[ok]) - slope * np.mean(x[ok])
        off = icpt / (1 - slope)                                      # constant offset, in units of lit black
        rec = np.median(d['hi'] / d['lo'])
        k = lambda r, o=0.0: (r - 1) * (1 - o) / (rec - 1)
        row = dict(clip=c, pairs=int(ok.sum()), part=int(part.sum()), black=round(float(np.median(d['lo'])), 3), white=round(float(np.median(d['hi'])), 3), strip=round(float(np.median(gm)), 3),
                   recorded=round(float(rec), 2), plain=round(float(plain), 2), sub=round(float(sub), 2), slope=round(float(slope), 2), offset=round(float(off), 3),
                   k_plain=round(float(k(plain)), 2), k_sub=round(float(np.median((sub - 1) * (1 - gm) / (d['hi'] / d['lo'] - 1))), 2), k_slope=round(float(k(slope, off)), 2))
        allk.append(row); print(S['key'], row)
    res[S['key']] = {a: round(float(np.median([r[a] for r in allk])), 3) for a in ('recorded', 'plain', 'sub', 'slope', 'offset', 'k_plain', 'k_sub', 'k_slope')}
    print('  ->', res[S['key']])
