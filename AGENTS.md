# Instructions for agents

This repo measures FPV goggle latency from high-speed video. [README.md](README.md) has the steps; read it
first. This file covers what goes wrong, what is tied to the original setup, and how to tell a right number
from a wrong one. The scripts were written for one setup, so expect to adapt them to your user's.

**The main risk is a wrong number that looks fine.** Some wrong settings crash. Others give a normal-looking
table that is off by 0.1 to 2 ms, which is as much as the differences between goggles.

## What is measured

Latency is the time from the monitor's change to the first goggle refresh that shows at least 3% of the full
black-to-white change, for every single flip. It is not an average and not the 50% point. A flip waits
between zero and one refresh for the next one, so the latencies spread evenly over one refresh (16.7 ms NTSC,
20 ms PAL). That spread is real: show it as a 1 ms histogram and don't smooth it.

## Before you start

Ask the user for whatever you can't find out yourself:

- which clips show which goggle, in what state (firmware, recording on or off), and NTSC or PAL
- the monitor's refresh rate, the camera's frame rate, and which side of the shot the eyepiece is on

The runs already in `scripts/sets.py` are the author's, and their footage isn't in the repo. Keep them as
examples and add your user's runs next to them.

Then run **one** clip of each goggle and check it before starting the whole run:

1. Open `check.png` and look at it. The box marked "monitor bar" must be on the monitor and "goggle bar" in
   the eyepiece.
2. Run this on the clip's result folder, with the refresh rates you expect for the goggle's panel (59.94 for
   NTSC, 50 for PAL) and for the monitor:

```sh
uv run python - out/RUN/reference/CLIP 59.94 240 <<'E'
import csv, sys, numpy as np
d, FPS = sys.argv[1], 960000 / 1001
S = np.load(d + '/signals.npz'); a, b = S['windows'][5]; G = S['goggle'][:, a:b]; g = G[len(G) // 2]
print('goggle light after one flip, % of its peak, frame by frame:', *np.rint(100 * g / g.max()).astype(int))
print(f'frames with the goggle white at the camera limit: {100 * (G > .97).mean():.0f}%')
rows = list(csv.DictReader(open(d + '/events.csv')))
for who, hz in zip(('goggle', 'monitor'), map(float, sys.argv[2:])):
    t = np.array([float(r[who + '_frame']) for r in rows if r[who + '_frame']]); f = np.arange(hz - .2, hz + .2, .005)
    s = np.abs(np.exp(2j * np.pi * np.outer(f / FPS, t)).mean(1))
    print(f'{who}: {len(t)} flips, best match near {hz:g} Hz is {f[s.argmax()]:.2f} Hz, score {s.max():.2f}')
E
```

- **`kind`** in `sets.py` comes from the light pattern. A short dip once per refresh (every 16 frames NTSC,
  about 19 PAL) is `gap`. Several dips per refresh (every 4 to 5 frames) is `strobe`. Don't guess this from
  the goggle's name.
- **Refresh rates**: the right rates scored 0.83 to 0.99 here, wrong ones 0.14 or less. If a score is low, stop
  and find out why. A high score confirms the rate you expected but can't find an unknown one:
  the page flips every 123 ms, so rates 8.13 Hz higher or lower score just as well. Check it against the light
  pattern.
- **White at the camera limit**: see "Overexposed whites" below.

## What is tied to the original setup

| Assumption | Where | If yours differs |
| --- | --- | --- |
| Monitor at 240 Hz | `generic.py`, the `/ 4` in `measure()` | Replace `4` with `RATE / <monitor Hz>`. **Nothing warns you if this is wrong.** With a 60 or 120 Hz monitor and an NTSC goggle, the flips also keep nearly the same timing to the panel for a whole clip, so film more clips, spread over several minutes (worked out, not tested). |
| Camera at 959.04 fps | `RATE` in `generic.py`, `FPS` in `verify_frames.py`, `PERIOD` in `sets.py`, the `/ 4` above | Change all four, and `FPS` in the diagnostic above. Tested at 479.52 fps: the strobing goggle stayed within 0.1 ms, the `gap` goggle read 0.5 ms too slow. Compare goggles only at the same frame rate. |
| Panel at 59.94 Hz (NTSC) or 50 Hz (PAL) | `PERIOD` in `sets.py` | Camera fps divided by panel Hz, to about 0.01. |
| 4 flashes per refresh for `strobe` | `pulses` and `SHARE` in `generic.py` | Set `pulses`; `SHARE` must cover a whole number of flashes. |
| Latency under about 4 refreshes | `kmax` in `measure()`, the five names and columns in `finalize.py` | Extend together. `latency.py` also only looks about 80 ms past a flip. |
| Eyepiece left, monitor right, split at x = 1100 | `XCUT`, `YCUT` environment variables | Move the split with `XCUT`. If the sides are swapped, also change `x >= XCUT` to `x < XCUT` in `side()` in `run_latency.py`. |
| 1920x1080 footage | `verify_frames.py`, defaults of `XCUT` and `YCUT` | Scale the numbers to your video's pixels. |
| Clip names `GX01<number>.MP4` | `_s()` in `sets.py`, `.MP4` in `batch.sh`, `ingest.py`, `verify_frames.py` | Change the pattern. |
| Linux, bash, Adwaita Sans | `batch.sh`, `FONT` in `chart.py` | Any variable font with optical size and weight axes works in `FONT`; for others, remove `set_variation_by_axes`. |
| Footage drive that supports hard links | `os.link` in `ingest.py` | exFAT doesn't. Copy another way, but keep the SHA-256 check and never overwrite a clip. |

The test page must be the version with the coloured bar and swapping stripes.

## Is the result right?

Check every set before you report it. These held for all eight sets this was tested on:

- `event-counts.csv`: `edge` is 4 to 5% of the flips (clip starts and ends). `monitor`, `baseline` and
  `no_change` together stay under 1%.
- `phase-summary.csv`: the median is within 0.5 ms of `fitted_onset_ms` + half a refresh, and the maximum is
  within 0.3 ms of `fitted_onset_ms` + one refresh. A goggle that delivers some pictures late can go over the
  maximum, so look at those flips before calling it an error.
- `phase-events.csv`: `panel_period_frames` equals the set's `period` to about 0.01.
- `phase-clips.csv`: the clip medians scatter by 0.3 to 0.8 ms (standard deviation).
- `verify_frames.py`: open the sheet and find the change yourself in a few flips. **Always do this for a new
  goggle, a new setup or changed timing code.**

| Symptom | Likely cause |
| --- | --- |
| Log says `0/81 flips used` for a PAL clip | Normal. That line is `latency.py`'s own timing, which `finalize.py` doesn't use. |
| `0 flips used` for an NTSC clip although bars were found | Monitor and eyepiece swapped (`check.png`). At low frame rates it is also normal for `gap` goggles. |
| `couldn't find a flipping monitor bar and goggle bar` | Wrong `XCUT`/`YCUT`, bar not in the shot, or old test page |
| `zero-size array to reduction operation` in `finalize.py` | No flip counted in a clip: NTSC/PAL mixed up, or a `gap` goggle set as `strobe` |
| Median 0.6 ms or more away from onset + half a refresh, maximum 1.5 ms or more too high, everything else normal | Wrong monitor refresh rate in `measure()` |
| `baseline` at 2 to 13% | A `strobe` goggle set as `gap`. It can also shift results by 0.1 ms with no symptom at all, so check the light pattern. |
| `AssertionError` in `generic.load` | Frame rate isn't `RATE`, or the level isn't 0.1. MKV files round the frame rate; use MP4. |
| ffmpeg: `fps 959 is too large` when cutting a clip | Add `-write_tmcd 0` |

**Overexposed whites** make a goggle read too fast, because the recorded change is smaller than the real one.
The diagnostic above showed about 40% of frames at the camera limit for the overexposed goggle (HDO2) and 0 to
8% for the others.
For `gap` goggles, `kappa2.py` measures the correction for `kappa`. For `strobe` goggles there is none: film
again with less exposure, or say in the report that the numbers may be slightly low.

## Changing the code

- Before you touch `latency.py`, `generic.py`, `run_latency.py` or `finalize.py`, keep a copy of a finished
  run's CSV files. Afterwards run the same clips again and compare. A change that isn't meant to alter
  results must give identical files.
- `batch.sh` skips clips that already have a `summary.json`. Delete or move a clip's `reference/` folder to
  measure it again, or you will be looking at old results.
- Don't adjust thresholds, screening rules or `kappa` to make a number look as expected. Find the cause.
- Don't drop slow or fast flips as outliers. If a rule removes flips, say which rule and how many.
- A clip needs about 1 GB of memory and 15 to 40 s. Choose `JOBS` to fit.
- Never commit `data/`, `out/` or footage, and never delete or overwrite the user's recordings.

## Reporting

- Give the median, 95th percentile, maximum and fitted onset, the number of flips, and the histogram. Leave
  out the minimum: it is a single flip and mostly noise.
- With about 8 clips per set, a median is good to roughly 0.2 to 0.3 ms. Don't rank goggles on less.
- PAL medians are about 2 ms higher than NTSC for the same goggle because the refresh is longer. Compare like
  with like.
- State the frame rate, NTSC or PAL, the 3% threshold, any `kappa` used and everything you changed in the code.
