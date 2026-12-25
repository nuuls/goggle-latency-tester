"""Latency of every flip of a run, pooled per set, from batch.sh's results. With `save` it writes phase-*.csv.

  uv run scripts/finalize.py RUN [save]
"""
import csv, json
import numpy as np
import generic as g
from sets import OUT, RUNS, args, pick
np.set_printoptions(linewidth=250, suppress=True)
argv = args('RUN [save]', 1)
SETS, out = pick(RUNS, argv[0]), OUT / argv[0]
root = out / 'reference'
inv = {r['name'][:-4]: r for r in json.loads((out / 'inventory.json').read_text())}
PRE_MAX = 0.03        # the refresh before the candidate must not already show the change
PRE_MIN = -0.10       # ... and a level far below black means the flip's black/white reference is broken


def stats(a):
    return dict(min_ms=round(float(a.min()), 6), p5_ms=round(float(np.percentile(a, 5)), 6), median_ms=round(float(np.median(a)), 6),
                mean_ms=round(float(a.mean()), 6), p95_ms=round(float(np.percentile(a, 95)), 6), max_ms=round(float(a.max()), 6))


def run(S, scale):
    rows, clips, counts = [], [], dict(followed=0, edge=0, monitor=0, baseline=0, no_change=0)
    for name in S['clips']:
        d = g.load(root / name, S['period'], S['kind'])
        m = g.measure(d, scale)
        nf = int(inv[name]['nb_frames'])
        edge = (d['t'] > g.GUARD_S) & (d['t'] < nf / g.RATE - g.GUARD_S)
        mon = np.isfinite(m['x']) & (d['noise_m'] < g.LEVEL / 2)
        pre = (m['resp'][:, 0] < PRE_MAX) & (m['resp'][:, 0] > PRE_MIN)
        found = m['first'] >= 0
        keep = edge & mon & pre & found
        counts['followed'] += d['n']; counts['edge'] += int((~edge).sum()); counts['monitor'] += int((edge & ~mon).sum())
        counts['baseline'] += int((edge & mon & ~pre).sum()); counts['no_change'] += int((edge & mon & pre & ~found).sum())
        for i in np.flatnonzero(keep):
            r = m['resp'][i]
            rows.append(dict(set=S['key'], device=S['device'], mode=S['mode'], clip=name, event=int(d['ev'][i]), clip_time_s=round(float(d['t'][i]), 5),
                             monitor_ref_frame=round(float(m['mt'][i]), 6), candidate_ref_frame=round(float(m['gt'][i]), 6), threshold_pct=3,
                             candidate_ms=round(float(m['x'][i]), 6), previous_change_pct=round(100 * r[0], 6),
                             candidate_change_pct=round(100 * r[1], 6), next_change_pct=round(100 * r[2], 6), third_change_pct=round(100 * r[3], 6),
                             fourth_change_pct=round(100 * r[4], 6), fifth_change_pct=round(100 * r[5], 6),
                             selected_refresh=['candidate', 'next', 'third', 'fourth', 'fifth'][m['first'][i]],
                             estimated_latency_ms=round(float(m['lat'][i]), 6), panel_period_frames=round(float(m['pp'][i]), 6),
                             eyepiece_minus_monitor_px=int(d['gy'][i] - d['my'][i])))
        v = m['lat'][keep]
        clips.append(dict(set=S['key'], clip=name, followed=d['n'], changes=len(v), **stats(v)))
    lat = np.array([r['estimated_latency_ms'] for r in rows]); x = np.array([r['candidate_ms'] for r in rows]); y = np.array([r['candidate_change_pct'] for r in rows]) / 100
    summary = dict(set=S['key'], device=S['device'], mode=S['mode'], threshold_pct=3, swing_correction=scale, clips=len(clips), changes=len(lat),
                   fitted_onset_ms=round(g.threshold(x, y, g.THRESH), 6), **stats(lat),
                   min_clip_median_ms=min(c['median_ms'] for c in clips), max_clip_median_ms=max(c['median_ms'] for c in clips),
                   clip_median_sd_ms=round(float(np.std([c['median_ms'] for c in clips], ddof=1)), 6))
    return rows, clips, summary, counts, (x, y)


if __name__ == '__main__':
    allrows, allclips, summaries, raw, cnts = [], [], [], [], []
    for S in SETS:
        k = S['kappa']
        rows, clips, summary, counts, (x, y) = run(S, k)
        allrows += rows; allclips += clips; summaries.append(summary); cnts.append(dict(set=S['key'], **counts, counted=len(rows)))
        print(S['key'], 'kappa', k, {a: summary[a] for a in ('changes', 'fitted_onset_ms', 'min_ms', 'p5_ms', 'median_ms', 'mean_ms', 'p95_ms', 'max_ms')}, counts)
        print('   clip medians', [round(c['median_ms'], 2) for c in clips], 'refresh chosen', {a: sum(r['selected_refresh'] == a for r in rows) for a in ('candidate', 'next', 'third', 'fourth', 'fifth')})
        fit = g.iso(x, y)
        cross = [round(g.threshold(x, y, lv), 2) for lv in (.03, .1, .25, .5, .75, .9)]
        print('   first-refresh level reaches 3/10/25/50/75/90% at delay', cross, 'ms')
        low = sorted(rows, key=lambda r: r['estimated_latency_ms'])[:6]
        print('   lowest:', [(r['clip'][-4:], r['event'], round(r['estimated_latency_ms'], 2), r['selected_refresh'][:4], round(r['previous_change_pct'], 1), round(r['candidate_change_pct'], 1), round(r['next_change_pct'], 1)) for r in low])
        high = sorted(rows, key=lambda r: -r['estimated_latency_ms'])[:4]
        print('   highest:', [(r['clip'][-4:], r['event'], round(r['estimated_latency_ms'], 2), r['selected_refresh'][:4], round(r['candidate_change_pct'], 1), round(r['next_change_pct'], 1), round(r['third_change_pct'], 1)) for r in high])
        if k != 1.0:
            _, _, s1, _, _ = run(S, 1.0)
            raw.append(s1)
            print('   without the swing correction:', {a: s1[a] for a in ('changes', 'fitted_onset_ms', 'min_ms', 'median_ms', 'p95_ms', 'max_ms')})
        else:
            raw.append(summary)
    if 'save' in argv[1:]:
        def write(path, rows):
            with path.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write(out / 'phase-events.csv', allrows); write(out / 'phase-clips.csv', allclips); write(out / 'phase-summary.csv', summaries)
        write(out / 'event-counts.csv', cnts)
        (out / 'uncorrected').mkdir(exist_ok=True)
        write(out / 'uncorrected/phase-summary.csv', raw)
        print('saved')
