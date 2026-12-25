"""latency.py for hand-held goggles next to the monitor: the goggle bar is the flipping line in the
eyepiece area (left part of the shot), the monitor bar the one on the right, however small the lag
between them. Stock latency.py tells the two apart by their lag and drops windows where the lag is
under 6 ms, which would leave out the fastest stretches of a fast goggle.

  uv run scripts/run_latency.py VIDEO OUT_ROOT [LEVEL]     (batch.sh runs it on a whole run)

The environment variables XCUT and YCUT (video px) move the border between eyepiece and monitor and the
top of the eyepiece area; CLIP (0..1) leaves out goggle and monitor pixels brighter than that.

Besides latency.py's outputs it writes clip.json: for every followed flip, how close the measured
goggle and monitor pixels come to the camera's white limit.
"""
import json
import os
import resource
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import latency as L

XCUT = float(os.environ.get('XCUT', 1100)) / (2 * L.LOW)   # video px -> low-res px
YCUT = float(os.environ.get('YCUT', 300)) / (2 * L.LOW)    # the page's text line can show at the top of the shot
CLIP = float(os.environ.get('CLIP', 0))                    # leave out pixels brighter than this (linear, 1 = limit)


def side(b):
    """1: eyepiece area, 0: monitor side, -1: neither."""
    x, y = (b['box'][0] + b['box'][2]) / 2, (b['box'][1] + b['box'][3]) / 2
    return 0 if x >= XCUT else (1 if y >= YCUT else -1)


def find_bars(c, P, min_lag=0.0, tries=40):
    amp = np.abs(c)
    dph = np.angle(c ** 2)
    noise = float(np.median(amp))
    a = L.strongest_bar(amp, dph, noise)
    if a is None:
        return None
    rest = amp.copy()
    last = a
    same = None
    for _ in range(tries):
        x0, y0, x1, y1 = last['box']
        rest[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
        b = L.strongest_bar(rest, dph, noise)
        if b is None:
            return same
        d = L.wrap(a['phi'] - b['phi'])
        lag = abs(d) / (4 * np.pi) * P
        if side(b) >= 0 and side(a) != side(b):
            break
        last, same = b, dict(lag=lag, same_screen=True)
    else:
        return same
    if side(a) < 0:
        return None
    mon, gog = (b, a) if side(a) else (a, b)
    mon['w'] = (c.ravel()[mon['pix']] * np.exp(-0.5j * mon['phi'])).real.astype(np.float32)
    return dict(mon=mon, gog=gog, lag=lag)


peaks = []   # one entry per rise_signal call: monitor, goggle, monitor, goggle, ...


def rise_signal(band, pre, post):
    d = band[post[0]:post[1]].mean(0) - band[pre[0]:pre[1]].mean(0)
    if not np.isfinite(d).all() or d.max() <= 0:
        peaks.append(None)
        return None, 0
    sel = d > 0.5 * d.max()
    top = band.max(0)
    peaks.append(dict(pixels=int(sel.sum()), over90=int((top[sel] >= 0.9).sum()), over98=int((top[sel] >= 0.98).sum()),
                      peak_median=float(np.median(top[sel])), after=float(band[post[0]:post[1]][:, sel].mean()),
                      before=float(band[pre[0]:pre[1]][:, sel].mean())))
    if CLIP:
        sel &= top < CLIP
        if sel.sum() < 8:
            return None, 0
    return band[:, sel].mean(1), int(sel.sum())


L.find_bars = find_bars
L.rise_signal = rise_signal
video, root = Path(sys.argv[1]), Path(sys.argv[2])
level = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
out = root / video.stem
L.analyze(video, out, level)
(out / 'clip.json').write_text(json.dumps(peaks))
print('Max RSS (KiB)', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
