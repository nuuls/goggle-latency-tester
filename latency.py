#!/usr/bin/env python3
"""Measure FPV goggle glass-to-glass latency from high-speed video.

Test page (thezonefpv latency-tester): black and white vertical stripes that swap
places on every flip (~123 ms), plus a horizontal bar at the mouse cursor that
continues the stripes in colour, magenta over white and green over black. The
camera films the monitor and, next to it, a goggle eyepiece that shows the FPV
camera's view of the monitor.

How it measures
  * Finding the bars: the bar is the only strongly coloured thing in the shot.
    (U+V)/2 from the video's chroma planes is high for magenta, low for green and
    neutral for black, white and grey, so the pixels where it flips every cycle
    are the bar, once on the monitor and once in the goggle. Both are found every
    two flip cycles (~0.5 s). The goggle's copy lags, which tells the two apart
    (this assumes the latency is under a quarter cycle, ~60 ms; check.png shows
    which bar was taken for which).
  * Following them: around each flip, each bar is followed frame by frame by
    matching its colour pattern, so a handheld goggle or camera is fine.
  * Timing: only the stripe pixels in a thin band directly above the bar that go
    from black to white count. (Not below it as well: the goggle picture is
    refreshed row by row, so the stripes below the bar change ~2 ms after the
    ones above, and one band across both would mix two timings.) Their
    brightness (converted to linear light) is scaled to 0 = before and 1 = after,
    and monitor and goggle are each timed at the first frame that shows --level
    (default 3%) of the change: the first visible change, the way you would
    count it frame by frame. Latency = goggle time minus monitor time. Flips land
    at random points of the FPV camera's frame, so the latencies should spread
    evenly from the fastest value over roughly one video frame; later ones are
    frames the link delivered late.
  * Partial frames: the FPV camera often catches a flip partway through an
    exposure. The goggle then shows a partly changed picture first and the full
    change one video frame later. That first, partial picture counts.
  * Flicker: the goggle display pulses (240 Hz here), which shows up as a ripple
    every few frames. Each frame is compared with earlier frames at the same
    point of that cycle, so the ripple doesn't trigger or delay the timing.

Usage:
  uv run latency.py VIDEO [VIDEO ...]
  uv run latency.py FOLDER          # every video below it, grouped by subfolder
  uv run latency.py VIDEO --exclude 150.5-155.9   # leave out a stretch (seconds), e.g. the goggle being moved

Any frame rate works (the frame windows around a flip scale with it), and a long
clip is worked through in pieces, so memory stays around 2 GB.

Outputs: out/<video>/ (or out/<folder>/<subfolder>/<video>/) with events.csv,
summary.json, latency.png (histogram), trace.png, check.png and signals.npz (the
brightness curves around every flip). A folder run also writes
out/<folder>/summary.csv and comparison.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

# (U+V)/2 of the decoded video: magenta high, green low, black/white/grey ~128
CHROMA = "[0:v]format=yuvj420p,extractplanes=u+v[u][v];[u][v]blend=all_mode=average"
LOW = 4          # the scene pass shrinks the chroma plane 4x more (1/8 of full res)
MARGIN = 12      # how far (chroma px) a bar may drift from its template around one flip
BAND, GAP = 6, 1  # stripe rows measured directly above the bar, and the gap to it (chroma px = 2 video px)
LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)  # video brightness -> ~linear light
REF_FPS = 960000 / 1001  # the frame windows around a flip are written in frames at this rate and scaled to the video's
DEFAULT_LEVEL = 0.03  # fraction of the brightness change that counts as visible
CHUNK = 12000        # a longer clip is worked through in pieces of about this many frames
CROP_BYTES = 1.2e9   # most memory the full-resolution crops around the bars may take at once
MIN_LAG_MS = 6.0     # two bars that flip closer together than this are on the same screen (a monitor draws top to bottom in ~4 ms)
LAG_SPREAD_MS = 40.0  # a window whose goggle lag is further than this from its piece's median was misread
VIDEO_EXT = {".mp4", ".mov", ".mkv"}


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------

_use_hw: bool | None = None  # None = not tried yet


def probe(path: Path) -> tuple[int, int, float, int | None]:
    """Width, height, frames per second and (when the file says) the number of frames."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    n = str(s.get("nb_frames", ""))
    return int(s["width"]), int(s["height"]), float(Fraction(s["r_frame_rate"])), int(n) if n.isdigit() else None


def iter_frames(path: Path, graph: str, w: int, h: int, batch: int = 64,
                start: int = 0, count: int | None = None, fps: float = 0.0):
    """Yield (first_index, uint8[n, h, w]) from an ffmpeg filtergraph ending in [out].

    start/count pick `count` frames from frame `start` on (needs fps); the index counts from start."""
    global _use_hw
    attempts = [True, False] if _use_hw is None else [_use_hw]
    for hw in attempts:
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if hw:
            cmd += ["-hwaccel", "cuda"]
        if start > 0:  # half a frame early, so the first frame kept is frame `start`
            cmd += ["-ss", f"{(start - 0.5) / fps:.6f}"]
        cmd += ["-i", str(path), "-filter_complex", graph, "-map", "[out]"]
        if count is not None:
            cmd += ["-frames:v", str(count)]
        cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        # ffmpeg's messages go to a file: decoding from a later start frame prints a timestamp message for
        # every few frames, which would fill a pipe nobody reads yet, and both sides would wait forever
        errors = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        fs, n = w * h, 0
        while True:
            buf = p.stdout.read(fs * batch)
            k = len(buf) // fs
            if k == 0:
                break
            yield n, np.frombuffer(buf[:k * fs], np.uint8).reshape(k, h, w)
            n += k
        p.wait()
        errors.seek(0)
        err = errors.read().decode(errors="replace")[-2000:]
        errors.close()
        if n > 0:
            if p.returncode != 0:
                raise RuntimeError(f"ffmpeg failed after {n} frames:\n{err}")
            _use_hw = hw
            return
        if not hw:
            raise RuntimeError(f"ffmpeg produced no frames:\n{err}")
        # hardware decode unavailable, retry on the CPU


def read_frame_bgr(path: Path, f: int, w: int, h: int, fps: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"] + (["-hwaccel", "cuda"] if _use_hw else [])
    cmd += (["-ss", f"{(f - 0.5) / fps:.6f}"] if f > 0 else []) + ["-i", str(path), "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()


def low_graph(w: int, h: int) -> str:
    return f"{CHROMA},scale={w}:{h}:flags=area,format=gray[out]"


def crops_graph(cw: int, ch: int, rects: list[tuple[int, int, int, int]]) -> tuple[str, int, int]:
    """Colour (U+V)/2 and brightness (shrunk to the chroma plane's size) of each rect
    (x, y, w, h) in chroma-plane coords, stacked side by side: colour rects, then brightness rects."""
    n = len(rects)
    H = max(r[3] for r in rects)
    W = 2 * sum(r[2] for r in rects)
    parts = ["[0:v]format=yuvj420p,split=2[a][b]",
             "[a]extractplanes=u+v[u][v]",
             f"[u][v]blend=all_mode=average,split={n}" + "".join(f"[c{i}]" for i in range(n)),
             f"[b]extractplanes=y,scale={cw}:{ch}:flags=area,split={n}" + "".join(f"[y{i}]" for i in range(n))]
    outs = []
    for tag in ("c", "y"):
        for i, (x, y, w, h) in enumerate(rects):
            parts.append(f"[{tag}{i}]crop={w}:{h}:{x}:{y},pad={w}:{H}:0:0[{tag}o{i}]")
            outs.append(f"[{tag}o{i}]")
    parts.append("".join(outs) + f"hstack=inputs={2 * n}[out]")
    return ";".join(parts), W, H


# --------------------------------------------------------------------------
# signal helpers
# --------------------------------------------------------------------------

def column_std(X: np.ndarray, block: int = 4096) -> np.ndarray:
    return np.concatenate([X[:, i:i + block].std(0, dtype=np.float32) for i in range(0, X.shape[1], block)])


def find_cycle(X: np.ndarray) -> float:
    """Frames per full flip cycle (two flips): the common spectral peak of the most variable pixels."""
    T = len(X)
    top = np.argsort(column_std(X))[-400:]
    n = 1 << (int(np.ceil(np.log2(T))) + 3)
    win = np.hanning(T).astype(np.float32)[:, None]
    spec = np.zeros(n // 2 + 1)
    for i in range(0, len(top), 50):
        x = X[:, top[i:i + 50]].astype(np.float32)
        x -= x.mean(0)
        spec += (np.abs(np.fft.rfft(x * win, n, axis=0)) ** 2).sum(1)
    f = np.arange(len(spec)) / n
    spec[(f < 3 / T) | (f > 1 / 20)] = 0
    k = int(np.argmax(spec))
    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    return n / (k + 0.5 * (a - c) / (a - 2 * b + c))


def fourier(X: np.ndarray, t: np.ndarray, P: float) -> np.ndarray:
    """Complex amplitude of each pixel at the flip-cycle frequency. X: [T, N] uint8."""
    cr = np.zeros(X.shape[1], np.float32)
    ci = np.zeros(X.shape[1], np.float32)
    s = np.zeros(X.shape[1], np.float32)
    w = 2 * np.pi * t / P
    cs, sn = np.cos(w).astype(np.float32), np.sin(w).astype(np.float32)
    for i in range(0, len(X), 256):
        x = X[i:i + 256].astype(np.float32)
        cr += cs[i:i + 256] @ x
        ci -= sn[i:i + 256] @ x
        s += x.sum(0)
    m = s / len(X)
    return ((cr - m * cs.sum()) + 1j * (ci + m * sn.sum())) * (2 / len(X))


def circ_mean(ph: np.ndarray, w: np.ndarray) -> float:
    return float(np.angle(np.sum(w * np.exp(1j * ph))))


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def parabolic(a: float, b: float, c: float) -> float:
    d = a - 2 * b + c
    return 0.0 if d >= 0 else float(np.clip(0.5 * (a - c) / d, -0.5, 0.5))


# --------------------------------------------------------------------------
# finding the bars
# --------------------------------------------------------------------------

def strongest_bar(amp: np.ndarray, dph: np.ndarray, noise: float) -> dict | None:
    """The strongest horizontal line of pixels that flip together (low res)."""
    ref = float(np.sort(amp.ravel())[-20:].mean())
    if ref < 20 * noise:
        return None
    strong = amp > 0.3 * ref
    nb = 72
    bins = ((dph[strong] + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    hist = np.bincount(bins, weights=amp[strong], minlength=nb)
    hist = sum(np.roll(hist, k) * wk for k, wk in zip(range(-2, 3), (1, 2, 3, 2, 1)))
    peak = (int(np.argmax(hist)) + 0.5) / nb * 2 * np.pi - np.pi
    mine = strong & (np.abs(np.angle(np.exp(1j * (dph - peak)))) < np.radians(40))
    mask = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    n, cl, st, _ = cv2.connectedComponentsWithStats(mask)
    sums = np.bincount(cl.ravel(), weights=(amp * mine).ravel(), minlength=n)
    best = None
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        if w >= 6 and w >= 2 * h and (best is None or sums[i] > sums[best]):  # bar-shaped
            best = i
    if best is None:
        return None
    comp = (cl == best) & mine
    x, y, w, h = (int(v) for v in st[best, :4])
    return dict(box=(x, y, x + w, y + h), phi=circ_mean(dph[comp], amp[comp]), pix=np.flatnonzero(comp))


def find_bars(c: np.ndarray, P: float, min_lag: float = 0.0, tries: int = 5) -> dict | None:
    """Monitor and goggle bar in one window's flip map c (complex, low res).

    Each column of a bar flips with one of two signs, so the doubled phase (c**2)
    is the same along a whole bar. The strongest such line is found, blanked out,
    and the next one found the same way, so a faint goggle bar next to a bright
    monitor bar still shows up. The bar whose flips lead is the monitor.

    A line that flips less than min_lag frames from the strongest one is on the same
    screen (the page's line of text flickers with the stripes behind it, or a second
    piece of the same bar is in view); it is blanked out too and the search goes on.
    When nothing else turns up, the result has only `lag` and same_screen=True."""
    amp = np.abs(c)
    dph = np.angle(c ** 2)
    noise = float(np.median(amp))
    a = strongest_bar(amp, dph, noise)
    if a is None:
        return None
    rest = amp.copy()
    last, same = a, None
    for _ in range(tries):
        x0, y0, x1, y1 = last["box"]
        rest[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6] = 0
        b = strongest_bar(rest, dph, noise)
        if b is None:
            return same
        d = wrap(a["phi"] - b["phi"])
        lag = abs(d) / (4 * np.pi) * P
        if lag >= min_lag:
            break
        last, same = b, dict(lag=lag, same_screen=True)
    else:
        return same
    mon, gog = (a, b) if d > 0 else (b, a)
    mon["w"] = (c.ravel()[mon["pix"]] * np.exp(-0.5j * mon["phi"])).real.astype(np.float32)
    return dict(mon=mon, gog=gog, lag=lag)


def flip_times(sig: np.ndarray) -> list[int]:
    """Indices where a +-square wave changes sign (hysteresis at 40% of its swing)."""
    th = 0.4 * float(np.percentile(np.abs(sig), 80))
    out, state, first = [], None, None
    for t, v in enumerate(sig):
        if state is None:
            if abs(v) > th:
                state = v > 0
            continue
        if (v > 0) != state:
            if first is None:
                first = t
        else:
            first = None
        if (v > th) if not state else (v < -th):
            out.append(first if first is not None else t)
            state, first = not state, None
    return out


# --------------------------------------------------------------------------
# around one flip
# --------------------------------------------------------------------------

def follow(S: np.ndarray, Y: np.ndarray, box, t0: int, t1: int, ref: tuple[int, int], m: int = MARGIN):
    """Follow a bar over frames t0..t1 and return the stripe rows directly above it.

    S: colour stack, Y: brightness stack (same coords), box: (x0, y0, x1, y1).
    The template is the bar's mean colour over frames ref; every frame is matched
    against it (|correlation|, so a bar whose colours have swapped still matches)
    at most 2 px from the previous frame's position, starting from the template's
    own frames. Returns (band[n, rows, cols] in linear light, at_edge[n], shift[n, (dy, dx)]);
    at_edge marks frames where the bar drifted to the edge of the search margin."""
    Hs, Ws = S.shape[1:]
    E = BAND + GAP
    x0, y0, x1, y1 = box
    if x1 - x0 > 240:  # a long bar: its middle part is plenty
        cx = (x0 + x1) // 2
        x0, x1 = cx - 120, cx + 120
    x0, y0, x1, y1 = max(x0, m), max(y0, m + E), min(x1, Ws - m), min(y1, Hs - m - E)
    if x1 - x0 < 8 or y1 - y0 < 3 or t0 < 0 or t1 > len(S):
        return None
    F = S[t0:t1, y0 - m:y1 + m, x0 - m:x1 + m].astype(np.float32) - 128
    G = LIN[Y[t0:t1, y0 - m - E:y1 + m + E, x0 - m:x1 + m]]
    R0 = F[ref[0] - t0:ref[1] - t0, m:-m, m:-m].mean(0)
    R0 -= R0.mean()
    prof = np.abs(R0).mean(1)
    if prof.max() <= 0:
        return None
    rows = np.flatnonzero(prof > 0.3 * prof.max())
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    band_rows = np.arange(E + r0 - GAP - BAND, E + r0 - GAP)  # directly above the bar
    bh, bw = R0.shape
    n = t1 - t0
    band = np.zeros((n, len(band_rows), bw), np.float32)
    edge = np.zeros(n, bool)
    shift = np.zeros((n, 2), np.float32)

    def step(i, prev, ref_peak):
        """Position in frame i, at most 1 px from prev = (iy, ix, dy, dx). While the bar is
        between colours the match is weak; the position is then held, because the stripes
        repeat and a drifting search could lock onto the neighbouring one."""
        res = np.abs(cv2.matchTemplate(F[i], R0, cv2.TM_CCORR))
        lim = np.full_like(res, -1)
        ys = slice(max(0, prev[0] - 1), prev[0] + 2)
        xs = slice(max(0, prev[1] - 1), prev[1] + 2)
        lim[ys, xs] = res[ys, xs]
        iy, ix = np.unravel_index(int(np.argmax(lim)), lim.shape)
        if ref_peak is not None and res[iy, ix] < 0.5 * ref_peak:
            iy, ix, dy, dx = prev
        else:
            dy = parabolic(*res[iy - 1:iy + 2, ix]) if 0 < iy < 2 * m else 0.0
            dx = parabolic(*res[iy, ix - 1:ix + 2]) if 0 < ix < 2 * m else 0.0
        # the brightness patch: the template area plus E rows above and below
        patch = cv2.getRectSubPix(G[i], (bw, bh + 2 * E), (ix + dx + (bw - 1) / 2, iy + dy + (bh + 2 * E - 1) / 2))
        band[i] = patch[band_rows]
        edge[i] = iy in (0, 2 * m) or ix in (0, 2 * m)
        shift[i] = (iy + dy - m, ix + dx - m)
        return (iy, ix, dy, dx), float(res[iy, ix])

    start = (ref[0] + ref[1]) // 2 - t0
    pos, peak = step(start, (m, m, 0.0, 0.0), None)
    p = pos
    for i in range(start + 1, n):
        p, _ = step(i, p, peak)
    p = pos
    for i in range(start - 1, -1, -1):
        p, _ = step(i, p, peak)
    return band, edge, shift


def rise_signal(band: np.ndarray, pre, post):
    """Mean brightness of the band pixels that go from black to white between pre and post."""
    d = band[post[0]:post[1]].mean(0) - band[pre[0]:pre[1]].mean(0)
    if not np.isfinite(d).all() or d.max() <= 0:
        return None, 0
    sel = d > 0.5 * d.max()
    return band[:, sel].mean(1), int(sel.sum())


def ripple_period(segments: list[np.ndarray]) -> int | None:
    """Whole-frame period of a display's flicker, from stretches where the picture is steady.

    A flickering display repeats the same brightness ripple every period, so a
    stretch minus itself one period earlier is nearly flat. Returns the shortest
    lag (2-16 frames, fewer for short stretches) that takes out most of the wobble, or None if no lag does."""
    segs = [s.astype(np.float64) for s in segments if len(s) >= 12]
    top = min(16, min((len(s) for s in segs), default=0) - 8)   # leave at least 8 frames to compare
    if top < 2:
        return None
    base = float(np.mean([s.var() for s in segs]))
    res = {p: float(np.mean([((s[p:] - s[:-p]) ** 2).mean() / 2 for s in segs])) for p in range(1, top + 1)}
    best = min(v for p, v in res.items() if p > 1)
    # a slow drift also shrinks under differencing, but then one frame back does as well
    if base <= 0 or best > 0.25 * base or best > 0.25 * res[1]:
        return None
    return min(p for p, v in res.items() if p > 1 and v <= 1.5 * best + 1e-12)


def change_time(s: np.ndarray, pre, post, search, level: float, period: int | None, hold: int = 4):
    """When s first shows `level` of its change from the pre to the post plateau (indices into s).

    s is scaled to 0 before and 1 after. A flickering display's ripple is taken out
    by comparing every frame with the pre-plateau frames at the same point of the
    flicker cycle. The change counts from the first frame at or above level whose
    following flicker cycle (`hold` frames when there is no flicker) also averages
    at or above it (so one stray frame doesn't count), linearly interpolated
    between that frame and the one before.
    Returns (time or None, cleaned signal, noise); noise is the largest leftover
    wobble before the change."""
    a, b = float(s[pre[0]:pre[1]].mean()), float(s[post[0]:post[1]].mean())
    if not np.isfinite(a) or not np.isfinite(b) or b - a <= 1e-6:
        return None, None, np.inf
    x = (s - a) / (b - a)
    if period:
        ph = np.arange(len(x)) % period
        for q in range(period):
            x[ph == q] -= x[pre[0]:pre[1]][ph[pre[0]:pre[1]] == q].mean()
    noise = float(np.abs(x[pre[0]:pre[1]]).max())
    hold = period or hold
    for t in range(max(search[0], 1), min(search[1], len(x) - hold)):
        if x[t] >= level and x[t:t + hold].mean() >= level:
            frac = (level - x[t - 1]) / (x[t] - x[t - 1]) if x[t - 1] < level else 1.0
            return t - 1 + float(frac), x, noise
    return None, x, noise


# --------------------------------------------------------------------------
# one video
# --------------------------------------------------------------------------

def stats(v) -> dict | None:
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()),
                max=float(v.max()), sd=float(v.std()))


def analyze(video: Path, out: Path, level: float = DEFAULT_LEVEL, exclude: list[tuple[float, float]] = ()) -> dict:
    """exclude: stretches (start s, end s) of the video to leave out, e.g. while the goggle is being moved."""
    out.mkdir(parents=True, exist_ok=True)
    W, H, fps, nframes = probe(video)
    cw, chh = W // 2, H // 2            # chroma plane of 4:2:0 video
    lw, lh = cw // LOW, chh // LOW
    log(f"{video.name}: {W}x{H} @ {fps:.3f} fps" + (f", {nframes} frames" if nframes else ""))

    # Frame windows around one flip, relative to the flip frame e from pass 1: (first, last), then
    # before / search / after as indices into that window. The numbers are frames at REF_FPS.
    fr = lambda v: int(round(v * fps / REF_FPS))
    M0, M1, m_pre, m_search, m_post = fr(-45), fr(46), (fr(5), fr(31)), (fr(31), fr(60)), (fr(60), fr(86))          # monitor: changes within a few frames of e
    G0, G1, g_pre, g_search, g_post = fr(-34), fr(114), (fr(4), fr(32)), (fr(32), fr(112)), (fr(112), fr(144))     # goggle: up to ~80 ms after e
    edge = max(-M0, M1, -G0, G1) + 2    # frames needed on both sides of a flip
    pad = MARGIN + BAND + GAP + 8

    # A long clip is worked through in pieces of about CHUNK frames, so memory stays bounded.
    more = int(round(0.3 * fps))        # extra frames decoded on both sides of a piece
    if nframes is None or nframes <= 1.5 * CHUNK:
        spans = [(0, None)]
    else:
        ed = np.linspace(0, nframes, int(round(nframes / CHUNK)) + 1).astype(int).tolist()
        spans = list(zip(ed[:-1], ed[1:]))

    rows, sigs, cycles, found = [], {}, [], []   # found: (frame, window) of every window with both bars
    nwin_all = same_screen = 0
    skip = [(a_ * fps, b_ * fps) for a_, b_ in exclude]   # in frames

    def excluded(f0, f1):
        return any(f0 < b_ and f1 > a_ for a_, b_ in skip)
    for a, b in spans:
        o = max(0, a - more)            # number of the first frame decoded for this piece
        cnt = None if b is None else min(nframes, b + more) - o

        # ---- pass 1: low-res colour, find the flip cycle and the two bars -------
        X = np.concatenate([blk.copy() for _, blk in iter_frames(video, low_graph(lw, lh), lw, lh, 512, o, cnt, fps)])
        T = len(X)
        c0, c1 = a - o, (T if b is None else min(T, b - o))   # flips are taken from frames c0..c1 of the piece
        X2 = X.reshape(T, -1)
        P = find_cycle(X2[c0:c1])
        if not np.isfinite(P) or P < 8:
            log(f"frames {o + c0}-{o + c1}: no flip cycle found")
            continue
        Hh = P / 2                           # frames per flip
        Wn = int(round(2 * P))
        nwin = max(1, int(round((c1 - c0) / Wn)))
        bounds = [(c0 + k * Wn, c0 + (k + 1) * Wn if k < nwin - 1 else c1) for k in range(nwin)]
        if len(spans) == 1:
            log(f"{T} frames, one flip every {Hh:.2f} frames ({Hh / fps * 1000:.1f} ms)")

        wins = []
        for wa, wb in bounds:
            if excluded(o + wa, o + wb):
                wins.append(None)
                continue
            c = fourier(X2[wa:wb], np.arange(wa, wb), P).reshape(lh, lw)
            w = find_bars(c, P, MIN_LAG_MS / 1000 * fps)
            if w and w.get("same_screen"):   # e.g. the goggle is out of the shot and only things on the monitor were found
                same_screen += 1
                w = None
            wins.append(w)
        base, nwin_all = nwin_all, nwin_all + nwin
        lags = np.array([w["lag"] for w in wins if w])
        if not len(lags):
            log(f"frames {o + c0}-{o + c1}: no flipping monitor bar and goggle bar found")
            continue
        lag = float(np.median(lags))
        for k, w in enumerate(wins):  # a window whose bars disagree with the rest was misread
            if w and abs(w["lag"] - lag) > LAG_SPREAD_MS / 1000 * fps:
                wins[k] = None
        ok = [k for k, w in enumerate(wins) if w]
        log(f"frames {o + c0}-{o + c1}: bars found in {len(ok)}/{nwin} windows; goggle lags by ~{lag:.0f} frames")
        if lag > 0.4 * Hh:
            log("WARNING: lag is close to a quarter cycle; check in check.png that the monitor/goggle bars aren't swapped")
        cycles.append(Hh)
        found += [(o + (bounds[k][0] + bounds[k][1]) // 2, wins[k]) for k in ok]

        # flips, from the monitor bar's low-res colour signal in each window
        events = []  # (frame in the piece, window)
        for k in ok:
            wa, wb = bounds[k]
            lo, hi = max(0, wa - Wn // 4), min(T, wb + Wn // 4)
            mw = wins[k]["mon"]
            x = X2[lo:hi, mw["pix"]].astype(np.float32)
            sig = (x - x.mean(0)) @ mw["w"] / np.abs(mw["w"]).sum()
            events += [(lo + t, k) for t in flip_times(sig)
                       if wa <= lo + t < wb and not excluded(o + lo + t + min(M0, G0), o + lo + t + max(M1, G1))]
        del X, X2

        # ---- pass 2: chroma-plane resolution around both bars --------------------
        def union(key, ks):
            bs = [wins[k][key]["box"] for k in ks]
            x0 = max(0, min(bx[0] for bx in bs) * LOW - pad)
            y0 = max(0, min(bx[1] for bx in bs) * LOW - pad)
            x1 = min(cw, max(bx[2] for bx in bs) * LOW + pad)
            y1 = min(chh, max(bx[3] for bx in bs) * LOW + pad)
            return x0, y0, x1 - x0, y1 - y0

        def span_of(ks):
            return max(0, bounds[ks[0]][0] - edge), min(T, bounds[ks[-1]][1] + edge)

        def crop_bytes(ks):
            g0, g1 = span_of(ks)
            return 2 * (g1 - g0) * sum(r[2] * r[3] for r in (union("mon", ks), union("gog", ks)))

        # the crops cover every position of a bar in a run of windows; a moving goggle makes that
        # area large, so the run is cut wherever the crops would take more than CROP_BYTES
        runs = []
        for k in ok:
            if runs and crop_bytes(runs[-1] + [k]) <= CROP_BYTES:
                runs[-1].append(k)
            else:
                runs.append([k])

        for ks in runs:
            g0, g1 = span_of(ks)
            n = g1 - g0
            rm, rg = union("mon", ks), union("gog", ks)
            graph, sw, sh = crops_graph(cw, chh, [rm, rg])
            Sm, Ym = np.zeros((n, rm[3], rm[2]), np.uint8), np.zeros((n, rm[3], rm[2]), np.uint8)
            Sg, Yg = np.zeros((n, rg[3], rg[2]), np.uint8), np.zeros((n, rg[3], rg[2]), np.uint8)
            xs = np.cumsum([0, rm[2], rg[2], rm[2], rg[2]])
            for n0, blk in iter_frames(video, graph, sw, sh, 64, o + g0, n, fps):
                n1 = min(n0 + len(blk), n)
                if n1 <= n0:
                    break
                kk = n1 - n0
                Sm[n0:n1] = blk[:kk, :rm[3], xs[0]:xs[1]]
                Sg[n0:n1] = blk[:kk, :rg[3], xs[1]:xs[2]]
                Ym[n0:n1] = blk[:kk, :rm[3], xs[2]:xs[3]]
                Yg[n0:n1] = blk[:kk, :rg[3], xs[3]:xs[4]]

            # ---- per flip: black -> white stripes next to the bar ----------------
            inrun = set(ks)
            for ev, k in events:
                if k not in inrun:
                    continue
                w = wins[k]
                e = ev - g0                      # the flip frame within the crops
                row = dict(event=len(rows), flip_frame=o + ev, time_s=round((o + ev) / fps, 3), window=base + k, used=0)

                def region(key, crop):
                    x0, y0, x1, y1 = w[key]["box"]
                    return (x0 * LOW - crop[0] - 3, y0 * LOW - crop[1] - 3, x1 * LOW - crop[0] + 3, y1 * LOW - crop[1] + 3)

                mb, gb = region("mon", rm), region("gog", rg)
                row.update(monitor_x=round((rm[0] + (mb[0] + mb[2]) / 2) * 2), monitor_y=round((rm[1] + (mb[1] + mb[3]) / 2) * 2),
                           goggle_x=round((rg[0] + (gb[0] + gb[2]) / 2) * 2), goggle_y=round((rg[1] + (gb[1] + gb[3]) / 2) * 2))
                fm = follow(Sm, Ym, mb, e + M0, e + M1, (e + M0 + m_pre[0], e + M0 + m_pre[1]))
                fg = follow(Sg, Yg, gb, e + G0, e + G1, (e + G0 + g_pre[0], e + G0 + g_pre[1]))
                if fm is not None and fg is not None:
                    sm, npx_m = rise_signal(fm[0], m_pre, m_post)
                    sg, npx_g = rise_signal(fg[0], g_pre, g_post)
                    lost = bool(fm[1].any() or fg[1].any())  # a bar drifted out of the tracking margin
                    row.update(monitor_pixels=npx_m, goggle_pixels=npx_g, tracking_lost=int(lost),
                               monitor_drift_y=round(2 * float(np.ptp(fm[2][:, 0])), 1),  # drift in video px (chroma px x 2)
                               monitor_drift_x=round(2 * float(np.ptp(fm[2][:, 1])), 1),
                               goggle_drift_y=round(2 * float(np.ptp(fg[2][:, 0])), 1),
                               goggle_drift_x=round(2 * float(np.ptp(fg[2][:, 1])), 1))
                    if sm is not None and sg is not None and not lost:
                        sigs[row["event"]] = (sm, sg)
                rows.append(row)
            del Sm, Ym, Sg, Yg

    if not found:
        raise RuntimeError("couldn't find a flipping monitor bar and goggle bar in any window")
    Hh = float(np.median(cycles))
    if len(spans) > 1:
        log(f"{len(spans)} pieces, bars found in {len(found)}/{nwin_all} windows, one flip every {Hh:.2f} frames ({Hh / fps * 1000:.1f} ms)")
    if same_screen:
        log(f"{same_screen} windows dropped: both bars flipped together (under {MIN_LAG_MS:.0f} ms apart), so they were on the same screen")

    # a display's flicker repeats every few frames; find that period in the steady stretch before each flip
    per_m = ripple_period([sm[m_pre[0]:m_pre[1]] for sm, _ in sigs.values()])
    per_g = ripple_period([sg[g_pre[0]:g_pre[1]] for _, sg in sigs.values()])
    for name, p in (("monitor", per_m), ("goggle", per_g)):
        if p:
            log(f"{name} flickers every {p} frames ({fps / p:.0f} Hz); comparing frames at the same point of the cycle")
    hold = max(2, fr(4))                 # frames a change must last when the display doesn't flicker

    traces = {}
    for row in rows:
        if row["event"] not in sigs:
            continue
        sm, sg = sigs[row["event"]]
        e = row["flip_frame"]
        tm, xm, noise_m = change_time(sm, m_pre, m_post, m_search, level, per_m, hold)
        tg, xg, noise_g = change_time(sg, g_pre, g_post, g_search, level, per_g, hold)
        if xm is None or xg is None:
            continue
        row.update(monitor_noise=round(noise_m, 3), goggle_noise=round(noise_g, 3))
        if tm is None or tg is None:
            continue
        t_mon, t_gog = e + M0 + tm, e + G0 + tg
        lat = t_gog - t_mon
        row.update(frames=round(lat, 2), ms=round(lat / fps * 1000, 2),
                   monitor_frame=round(t_mon, 2), goggle_frame=round(t_gog, 2))
        # the steady stretch before the change must be well below the level, or the level means nothing
        if noise_m < level / 2 and noise_g < level / 2 and lat > 0:
            row["used"] = 1
            traces[row["event"]] = (np.arange(e + M0, e + M1) - t_mon, xm, np.arange(e + G0, e + G1) - t_mon, xg)
    timed = sum("frames" in r for r in rows)
    if timed and sum(r["used"] for r in rows) < timed / 2:
        log(f"WARNING: most flips are too noisy before the change for --level {level}; try a higher level")

    fields = ["event", "flip_frame", "time_s", "window", "frames", "ms", "monitor_frame", "goggle_frame",
              "monitor_noise", "goggle_noise", "monitor_pixels", "goggle_pixels", "tracking_lost",
              "monitor_drift_x", "monitor_drift_y", "goggle_drift_x", "goggle_drift_y",
              "monitor_x", "monitor_y", "goggle_x", "goggle_y", "used"]
    with open(out / "events.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    if sigs:   # the brightness curves (linear light, not yet scaled to 0..1) of every flip that was followed
        ids = sorted(sigs)
        first = {r["event"]: r["flip_frame"] for r in rows}
        np.savez_compressed(
            out / "signals.npz", event=np.array(ids), fps=fps, level=level,
            monitor=np.stack([sigs[i][0] for i in ids]).astype(np.float32),
            goggle=np.stack([sigs[i][1] for i in ids]).astype(np.float32),
            monitor_first_frame=np.array([first[i] + M0 for i in ids]),
            goggle_first_frame=np.array([first[i] + G0 for i in ids]),
            windows=np.array([m_pre, m_search, m_post, g_pre, g_search, g_post]))

    used = [r for r in rows if r["used"]]
    summary = dict(video=str(video), fps=fps, frame_ms=round(1000 / fps, 4), flip_frames=round(Hh, 2),
                   measured="black -> white stripes directly above the bar; monitor and goggle each timed at the "
                            "first frame showing `level` of the change (first visible change)",
                   level=level, monitor_flicker_frames=per_m, goggle_flicker_frames=per_g,
                   windows_with_bars=f"{len(found)}/{nwin_all}", flips=len(rows), flips_used=len(used),
                   excluded_s=[list(x) for x in exclude])
    st = stats([r["frames"] for r in used])
    print(f"\n{video.name}: {fps:.2f} fps, 1 frame = {1000 / fps:.3f} ms, {len(used)}/{len(rows)} flips used, "
          f"time to the first {level:.0%} of the change")
    if st:
        ms = {k_: (v / fps * 1000 if k_ != "n" else v) for k_, v in st.items()}
        summary["frames"] = {k_: round(v, 2) for k_, v in st.items()}
        summary["ms"] = {k_: round(v, 2) for k_, v in ms.items()}
        print(f"{'':<8}{'min':>8}{'median':>9}{'mean':>9}{'max':>8}{'sd':>7}")
        print(f"{'frames':<8}{st['min']:>8.2f}{st['median']:>9.2f}{st['mean']:>9.2f}{st['max']:>8.2f}{st['sd']:>7.2f}")
        print(f"{'ms':<8}{ms['min']:>8.2f}{ms['median']:>9.2f}{ms['mean']:>9.2f}{ms['max']:>8.2f}{ms['sd']:>7.2f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    plots(out, video.name, rows, traces, fps, level)
    f_mid, w_mid = found[len(found) // 2]
    check_image(out, video, W, H, w_mid, f_mid, fps)
    return dict(summary=summary, rows=rows)


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3


def _style(ax):
    ax.set_facecolor("#ffffff")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(obj, **kw):
    leg = obj.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(INK)


def _hist(ax, values, edges, color):
    """1 ms buckets as separate bars with a small gap."""
    counts, _ = np.histogram(values, edges)
    ax.bar(edges[:-1], counts, width=edges[1] - edges[0], align="edge", color=color,
           edgecolor="#ffffff", linewidth=1.5, zorder=3)
    ax.grid(False, axis="x")
    ax.yaxis.get_major_locator().set_params(integer=True)
    return counts


def _edges(values, width=1.0):
    lo, hi = np.floor(min(values) / width) * width, np.ceil(max(values) / width) * width
    return np.arange(lo, hi + width / 2 + (width if hi == lo else 0), width)


def plots(out: Path, name: str, rows, traces, fps, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = [r["ms"] for r in rows if r["used"]]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
    _style(ax)
    if v:
        _hist(ax, v, _edges(v), SERIES[0])
        ax.set_title(f"{name}: time until the goggle shows a flip "
                     f"({len(v)} flips, fastest {min(v):.1f} ms, median {np.median(v):.1f} ms)",
                     color=INK, fontsize=10, loc="left")
    ax.set_xlabel(f"monitor → goggle latency to the first {level:.0%} of the change (ms, 1 ms buckets)",
                  color=INK2, fontsize=9)
    ax.set_ylabel("flips", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "latency.png", facecolor="#ffffff")
    plt.close(fig)

    # the median flip: monitor vs goggle brightness
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=130)
    _style(ax)
    used = [r for r in rows if r["used"] and r["event"] in traces]
    if used:
        r = sorted(used, key=lambda r: r["frames"])[len(used) // 2]
        tm_, sm, tg_, sg = traces[r["event"]]
        lat = r["frames"]
        ax.plot(tm_, sm, color=SERIES[0], linewidth=2, label="monitor, stripes above the bar")
        ax.plot(tg_, sg, color=SERIES[1], linewidth=1.5, label="goggle, stripes above the bar (ripple = display flicker)")
        ax.axhline(level, color=AXIS, linewidth=1)
        ax.scatter([0, lat], [level, level], s=40, color=SERIES[:2], edgecolors="#ffffff", zorder=4)
        ax.annotate(f"{lat:.1f} frames = {lat / fps * 1000:.1f} ms", xy=(lat, level), xytext=(lat + 3, level - 0.22),
                    color=INK, fontsize=9)
        ax.set_xlim(-30, max(80, lat + 50))
        ax.set_ylim(-0.35, 1.6)
        ax.set_title(f"Black → white, flip {r['event']} (the median one)", color=INK, fontsize=10, loc="left")
        _legend(ax, loc="upper left")
    ax.set_xlabel("frames from the monitor's change", color=INK2, fontsize=9)
    ax.set_ylabel("brightness (0 = black, 1 = white)", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "trace.png", facecolor="#ffffff")
    plt.close(fig)


def check_image(out: Path, video: Path, W: int, H: int, win: dict, f: int, fps: float):
    """One frame with the monitor and goggle bars marked, plus close-ups."""
    frame = read_frame_bgr(video, f, W, H, fps)
    s = LOW * 2  # low-res -> full-res
    tiles, marked = [], frame.copy()
    for key, label, color in (("mon", "monitor bar", (0, 200, 0)), ("gog", "goggle bar", (0, 0, 255))):
        x0, y0, x1, y1 = (v * s for v in win[key]["box"])
        cv2.rectangle(marked, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), color, 3)
        cv2.putText(marked, label, (x0, max(30, y0 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = max(120, (x1 - x0) // 2 + 40)
        a, b = max(0, cx - half), min(W, cx + half)
        c, d = max(0, cy - half * 9 // 16), min(H, cy + half * 9 // 16)
        crop = frame[c:d, a:b].copy()
        cv2.rectangle(crop, (x0 - 4 - a, y0 - 4 - c), (x1 + 4 - a, y1 + 4 - c), color, 2)
        crop = cv2.resize(crop, (640, int(640 * crop.shape[0] / crop.shape[1])), interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        tiles.append(crop)
    top = cv2.resize(marked, (1280, 720), interpolation=cv2.INTER_AREA)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    cv2.imwrite(str(out / "check.png"), np.vstack([top, np.hstack(tiles)]))


def _row(group, video, rows, fps):
    used = [e for e in rows if e["used"]]
    st = stats([e["ms"] for e in used]) or {}
    r2 = lambda v: None if v is None else round(v, 2)
    return dict(group=group, video=video, flips=len(rows), flips_used=len(used),
                median_ms=r2(st.get("median")), mean_ms=r2(st.get("mean")), sd_ms=r2(st.get("sd")),
                min_ms=r2(st.get("min")), max_ms=r2(st.get("max")),
                median_frames=r2(st["median"] * fps / 1000) if st else None)


def comparison(root_out: Path, results: list[dict], level: float):
    """Per-video and per-group table plus one latency histogram per group, for a folder run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(r["group"] for r in results))
    table = [_row(r["group"], r["video"], r["rows"], r["fps"]) for r in results]
    for g in groups:
        rs = [x for x in results if x["group"] == g]
        table.append(_row(g, "ALL", [e for x in rs for e in x["rows"]], rs[0]["fps"]))
    with open(root_out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        wr.writeheader()
        wr.writerows(table)

    fmt = lambda v: f"{v:.1f}" if v is not None else "-"
    print(f"\n{'group':<12}{'video':<14}{'flips used':>11}{'min ms':>9}{'median':>8}{'mean':>8}{'max':>7}{'sd':>7}")
    for t in table:
        print(f"{t['group']:<12}{t['video']:<14}{t['flips_used']:>6}/{t['flips']:<4}{fmt(t['min_ms']):>9}"
              f"{fmt(t['median_ms']):>8}{fmt(t['mean_ms']):>8}{fmt(t['max_ms']):>7}{fmt(t['sd_ms']):>7}")

    vals = {g: [e["ms"] for r in results if r["group"] == g for e in r["rows"] if e["used"]] for g in groups}
    allv = [v for vs in vals.values() for v in vs]
    if not allv:
        return
    edges = _edges(allv)
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 1.2 + 2.4 * len(groups)), dpi=130,
                             sharex=True, sharey=True, squeeze=False)
    for i, (ax, g) in enumerate(zip(axes[:, 0], groups)):
        _style(ax)
        v = vals[g]
        if v:
            _hist(ax, v, edges, SERIES[i % len(SERIES)])
            nvid = sum(1 for r in results if r["group"] == g)
            ax.set_title(f"{g}: {len(v)} flips from {nvid} videos, fastest {min(v):.1f} ms, "
                         f"median {np.median(v):.1f} ms", color=INK, fontsize=10, loc="left")
        ax.set_ylabel("flips", color=INK2, fontsize=9)
    axes[-1, 0].set_xlabel(f"monitor → goggle latency to the first {level:.0%} of the change (ms, 1 ms buckets)",
                           color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(root_out / "comparison.png", facecolor="#ffffff")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="videos, or folders of videos")
    ap.add_argument("--out", type=Path, default=Path("out"), help="output root (default out/)")
    ap.add_argument("--level", type=float, default=DEFAULT_LEVEL,
                    help="fraction of the brightness change that counts as visible (default %(default)s)")
    ap.add_argument("--exclude", action="append", default=[], metavar="START-END",
                    help="leave out this stretch of the video, in seconds (e.g. 150.5-155.9); can be given several times")
    args = ap.parse_args()
    try:
        exclude = [tuple(float(v) for v in x.split("-")) for x in args.exclude]
        assert all(len(x) == 2 and x[0] < x[1] for x in exclude)
    except (ValueError, AssertionError):
        ap.error("--exclude takes START-END in seconds, e.g. 150.5-155.9")

    jobs = []  # (video, out dir, group, root out dir)
    for inp in args.inputs:
        if inp.is_dir():
            vids = sorted(p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT)
            if not vids:
                log(f"no videos in {inp}")
            for v in vids:
                rel = v.parent.relative_to(inp)
                group = str(rel) if str(rel) != "." else inp.name
                jobs.append((v, args.out / inp.name / rel / v.stem, group, args.out / inp.name))
        else:
            jobs.append((inp, args.out / inp.stem, None, None))

    results, failed = {}, 0
    for v, o, g, root in jobs:
        try:
            r = analyze(v, o, args.level, exclude)
        except Exception as ex:  # keep going with the other videos
            log(f"{v.name}: FAILED: {ex}")
            failed += 1
            continue
        if root is not None:
            results.setdefault(root, []).append(dict(group=g, video=v.stem, rows=r["rows"], fps=r["summary"]["fps"]))
    for root, rs in results.items():
        comparison(root, rs, args.level)
        print(f"\nwrote {root}/summary.csv and comparison.png")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
