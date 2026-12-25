"""How the screening rules in finalize.py would change each set: latencies with and without them, and how far the
picture had already changed in the refresh before the first one that counts.

  uv run scripts/screen.py RUN [KAPPA ...]     # also try these swing corrections on every set
"""
import json
import numpy as np
import generic as g
from sets import OUT, RUNS, args, pick
np.set_printoptions(linewidth=250, suppress=True, precision=2)
argv = args('RUN [KAPPA ...]', 1)
SETS, out = pick(RUNS, argv[0]), OUT / argv[0]
root = out / 'reference'
inv = {r['name'][:-4]: r for r in json.loads((out / 'inventory.json').read_text())}
for S in SETS:
    for scale in sorted({1.0, S['kappa'], *map(float, argv[1:])}):
        X, LAT, R, NG, T = [], [], [], [], []
        for name in S['clips']:
            d = g.load(root / name, S['period'], S['kind']); m = g.measure(d, scale)
            nf = int(inv[name]['nb_frames'])
            ok = (d['t'] > g.GUARD_S) & (d['t'] < nf / g.RATE - g.GUARD_S) & np.isfinite(m['x']) & (m['first'] >= 0)
            X += list(m['x'][ok]); LAT += list(m['lat'][ok]); R += list(m['resp'][ok]); NG += list(d['noise_g'][ok]); T += list(m['good'][ok])
        X, LAT, R, NG, T = map(np.array, (X, LAT, R, NG, T))
        pre = R[:, 0]
        def s(mask):
            v = LAT[mask]
            return f'n={mask.sum():4d} med={np.median(v):6.3f} mean={v.mean():6.3f} p95={np.percentile(v, 95):6.3f} min={v.min():5.2f}'
        print(S['key'], 'scale', scale)
        print('   all            ', s(np.ones(len(X), bool)))
        print('   |pre|<3%       ', s(np.abs(pre) < .03))
        print('   pre<3%         ', s(pre < .03))
        print('   good anchors   ', s(T))
        print('   noise_g<3%     ', s(NG < .03))
        bad = np.abs(pre) >= .03
        print('   dropped by |pre|: delay', np.sort(X[bad]).round(1), 'pre%', np.sort(100 * pre[bad]).round(1))
        print('   pre% by candidate delay bin (median, p5, p95):')
        for a in range(-5, int(S['period'] * g.DT) + 1, 3):
            q = (X >= a) & (X < a + 3)
            if q.sum():
                print(f'      {a:3d}..{a+3:3d} ms n={q.sum():3d}', np.percentile(100 * pre[q], [5, 50, 95]).round(2), ' cand%', np.percentile(100 * R[q, 1], [5, 50, 95]).round(1), ' next%', np.percentile(100 * R[q, 2], [5, 50, 95]).round(1))
