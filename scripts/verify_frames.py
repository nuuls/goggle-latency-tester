"""Frame strips of single flips: monitor bar area and eyepiece bar area, one column per camera frame, to compare with the computed latency by eye.
Three flips per set (about 5, 11 and 17 ms), from finalize.py's saved results.

  uv run scripts/verify_frames.py RUN FOOTAGE_DIR SHEET.png
"""
import csv, subprocess
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw
from sets import OUT, RUNS, args, pick
run, footage, sheet_png = args('RUN FOOTAGE_DIR SHEET.png', 3)[:3]
SETS, out = pick(RUNS, run), OUT / run
FPS = 960000 / 1001
ev = list(csv.DictReader(open(out / 'phase-events.csv')))
picks = []
for S in SETS:
    rows = [r for r in ev if r['set'] == S['key'] and float(r['clip_time_s']) < 3]
    for want in (5, 11, 17):
        picks.append(min(rows, key=lambda r: abs(float(r['estimated_latency_ms']) - want)))
def strip(r):
    ref = {e['event']: e for e in csv.DictReader(open(out / 'reference' / r['clip'] / 'events.csv'))}[r['event']]
    mt, lat = float(r['monitor_ref_frame']), float(r['estimated_latency_ms'])
    f0, n = int(mt) - 3, 30
    gx, gy, mx, my = (int(float(ref[k])) for k in ('goggle_x', 'goggle_y', 'monitor_x', 'monitor_y'))
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', str(Path(footage) / f"{r['clip']}.MP4"), '-vf', f"select='between(n,{f0},{f0+n-1})',scale=1920:1080", '-frames:v', str(n), '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)
    assert len(F) == n
    w = 64
    def crop(f, x, y, hx, hy): x = min(max(x, hx), 1920 - hx); y = min(max(y, hy), 1080 - hy); return Image.fromarray(f[y-hy:y+hy, x-hx:x+hx]).resize((w, int(w * hy / hx)))
    im = Image.new('RGB', (w * n + 4, 60 + 64 + 128), '#222'); d = ImageDraw.Draw(im)
    gf = mt + lat / 1000 * FPS
    d.text((4, 2), f"{r['clip']} flip {r['event']} {r['mode']}  computed latency {lat:.2f} ms = {lat/1000*FPS:.1f} frames; monitor change at frame {mt:.2f}, goggle at {gf:.2f} (first-refresh level {float(r['candidate_change_pct']):.0f}%, {r['selected_refresh']})", fill='white')
    for i, f in enumerate(F):
        k = f0 + i
        d.text((i * w + 4, 22), f'{k - mt:+.1f}', fill='#ff6' if abs(k - gf) < 1 or abs(k - mt) < 1 else '#aaa')
        im.paste(crop(f, mx, my, 50, 50), (i * w, 44)); im.paste(crop(f, gx, gy, 32, 64), (i * w, 112))
    return im
with ThreadPoolExecutor(3) as ex: ims = list(ex.map(strip, picks))
W = max(i.width for i in ims); H = sum(i.height + 6 for i in ims)
sheet = Image.new('RGB', (W, H)); y = 0
for i in ims: sheet.paste(i, (0, y)); y += i.height + 6
sheet.save(sheet_png); print(sheet.size)
