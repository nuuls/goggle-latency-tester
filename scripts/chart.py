"""Shareable chart: a table of the sets and a histogram of each in 1 ms bins, from finalize.py's saved results.

  uv run scripts/chart.py CHART     # a name from CHARTS in sets.py; saved as out/<run>/CHART.png

Uses the Adwaita Sans font (FONT below).
"""
import csv
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sets import CHARTS, OUT, args, pick

FONT = '/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf'
name = args('CHART', 1)[0]
chart = pick(CHARTS, name)
png = OUT / chart['run'] / f'{name}.png'
ink, muted, grid, axis, bg, gray = '#f4f7fc', '#b3bfce', '#303b4c', '#516074', '#101621', '#aab6c7'
ROWS = [(OUT / run, *row) for run, *row in chart['rows']]
FOLDERS = {d for d, *_ in ROWS}


def read(folder, name):
    with (folder / name).open(newline='') as f:
        return [{'set': 'release', **r} for r in csv.DictReader(f)]


summary = {(d, r['set']): r for d in FOLDERS for r in read(d, 'phase-summary.csv')}
events = {d: read(d, 'phase-events.csv') for d in FOLDERS}
end = 2 * int(max(float(r['max_ms']) for r in (summary[d, k] for d, k, _, _ in ROWS)) // 2 + 1)
data = []
for d, key, name, color in ROWS:
    s = summary[d, key]
    vals = np.array([float(r['estimated_latency_ms']) for r in events[d] if r['set'] == key])
    n = int(s['changes'])
    assert len(vals) == n and np.all((vals >= 0) & (vals < end))
    stats = np.percentile(vals, [50, 95, 100])
    np.testing.assert_allclose(stats, [float(s[k]) for k in ('median_ms', 'p95_ms', 'max_ms')], rtol=0, atol=.0000011)
    counts = np.bincount(vals.astype(int), minlength=end)
    share = 100 * counts / n
    assert counts.sum() == n and share.max() <= 10
    labels = [str(n), f"{float(s['fitted_onset_ms']):.2f}", *(f'{x:.2f}' for x in stats)]
    print(name, labels, 'bins', counts.tolist())
    data.append((name, color, labels, share))

W, S = 2534, 3
H = 580 + 346 * len(data) + (78 if chart['footnote'] else 0)   # the table, the histograms and the space below
im = Image.new('RGB', (W * S, H * S), bg)
draw = ImageDraw.Draw(im)


@lru_cache(None)
def font(size, weight=500, opsz=30):
    f = ImageFont.truetype(FONT, round(size * S))
    f.set_variation_by_axes([opsz, weight])
    return f


def xy(*v): return tuple(round(x * S) for x in v)


def txt(x, y, s, size=42, weight=500, c=ink, anchor='ls', tab=False, opsz=30):
    f = font(size, weight, opsz)
    kwargs = dict(font=f, anchor=anchor, features=['tnum'] if tab else [])
    bound = draw.textbbox(xy(x, y), s, **kwargs)
    assert min(bound[:2]) >= 0 and bound[2] <= W * S and bound[3] <= H * S
    draw.text(xy(x, y), s, fill=c, **kwargs)
    return np.array(bound) / S


def line(x0, x1, y, c=grid, thickness=2):
    draw.rectangle((round(x0 * S), round((y - thickness / 2) * S), round(x1 * S) - 1, round((y + thickness / 2) * S) - 1), fill=c)


def dot(x, y, r, c): draw.ellipse(xy(x - r, y - r, x + r, y + r), fill=c)


def bar(x1, x2, base, h, c):
    rad = min(4.5, h / 2)
    draw.rounded_rectangle(xy(x1, base - h, x2, base), radius=round(rad * S), fill=c)
    draw.rectangle(xy(x1, base - h + rad, x2, base), fill=c)


left, right = 84, W - 84
title = txt(left, 130, 'Glass-to-glass latency', 74, 690, opsz=32)
unit = txt(title[2] + 20, 130, '(ms)', 59, 500, muted)
sub = txt(right, 124, chart['subtitle'], 43, 480, muted, 'rs')
assert sub[0] > unit[2] + 80
cols = [1180, 1545, 1825, 2166, right]
headers = ['Flips', 'Fitted onset', 'Median', '95th pct.', 'Max']
txt(left, 244, chart['column'], 42, 510, muted)
for col, h in zip(cols, headers): txt(col, 244, h, 42, 510, muted, 'rs')
line(left, right, 280, thickness=2.5)
rh = 108
for k, (name, color, labels, shares) in enumerate(data):
    center = 280 + (k + .5) * rh
    dot(left + 16, center + 3, 15, color)
    bounds = [txt(left + 56, center + 20, name, 46, 610)]
    for j, (col, val) in enumerate(zip(cols, labels)):
        med = j == 2
        bounds.append(txt(col, center + 20, val, 50 if med else 47, 720 if med else 450, ink, 'rs', tab=True))
    assert min(b[0] - a[2] for a, b in zip(bounds, bounds[1:])) > 40, (name, bounds)
    line(left, right, center + rh / 2)
hy = 280 + len(data) * rh + 106
txt(left, hy, 'Share of flips by latency', 49, 620)
txt(right, hy, '1 ms bins', 42, 480, muted, 'rs')
x0, x1 = 930, 2430
step = (x1 - x0) / end
ph = 176
for k, (name, color, labels, shares) in enumerate(data):
    top = hy + 56 + k * (ph + 62)
    base = top + ph
    dot(left + 13, top + ph / 2, 12, color)
    bound = txt(left + 44, top + ph / 2 + 14, name, 41, 600)
    assert bound[2] < x0 - 100, (name, bound, x0)
    for v in (0, 5, 10):
        y = base - ph * v / 10
        line(x0, x1, y, grid if v else axis)
        txt(x0 - 26, y + 11, f'{v}%', 33, 450, gray, 'rs', tab=True)
    for i, share in enumerate(shares):
        if share: bar(x0 + i * step + 3, x0 + (i + 1) * step - 3, base, ph * share / 10, color)
for v in range(0, end + 1, 2):
    txt(x0 + v * step, base + 54, str(v), 37, 470, muted, 'ms', tab=True)
txt((x0 + x1) / 2, base + 128, 'Latency (ms)', 42, 520, muted, 'ms')
if chart['footnote']: txt(left, base + 206, chart['footnote'], 36, 450, muted)
print('H', H, 'last baseline', base, 'bottom whitespace', H - base - 128)
im = im.resize((W, H), Image.Resampling.LANCZOS)
im.save(png, compress_level=8)
print('wrote', png)
