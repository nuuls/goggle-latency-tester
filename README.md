# goggle-latency-tester

Measures the glass-to-glass latency of FPV goggles from high-speed video.

A high-speed camera films a monitor and, next to it, a goggle eyepiece that shows the FPV camera's
view of that monitor. The monitor runs the [latency-tester](https://github.com/thezonefpv/latency-tester)
page, whose black and white stripes swap places every ~123 ms. Latency is the time from the swap on the
monitor to the first goggle refresh that shows at least 3% of the change, measured for every flip.

It is meant to be run with an AI coding agent. [AGENTS.md](AGENTS.md) tells the agent how to adapt the scripts
to your monitor, camera and goggles, and how to check the results.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`/`ffprobe` on the PATH. uv installs Python 3.13 and the
packages on the first run. Decoding uses an NVIDIA GPU when ffmpeg can, otherwise the CPU. `chart.py` uses
the Adwaita Sans font from `/usr/share/fonts/Adwaita/`.

## Recording

- GoPro at 1080p and 959.04 fps, 10 s clips. The scripts expect this frame rate.
- Eyepiece on the left of the shot, monitor on the right, with the coloured bar (it sits at the mouse
  cursor) visible in both.
- Film the clips of one goggle back to back, so each set is a range of clip numbers.
- Avoid overexposing the goggle's white stripes. Clipped whites make the goggle read too fast; `kappa2.py`
  measures the correction for goggles with a rolling dark strip.

## Measuring a run

A run is a folder in `out/` with one or more sets of clips. Git ignores `out/`.

1. Add the run to `RUNS` in [scripts/sets.py](scripts/sets.py): which clips belong to which goggle, NTSC or
   PAL, and how its panel lights up.
2. Run the steps, here for the run `3pct-GX017801-GX017817`:

```sh
run=3pct-GX017801-GX017817
uv run scripts/ingest.py $run CARD_DIR FOOTAGE_DIR   # copy the clips from the SD card and verify them
scripts/batch.sh $run FOOTAGE_DIR                    # follow both bars in every clip (JOBS=n at once, default 4)
uv run scripts/finalize.py $run save                 # latency of every flip, pooled per set
uv run scripts/verify_frames.py $run FOOTAGE_DIR sheet.png   # single flips frame by frame, to check by eye
```

3. Add a chart to `CHARTS` in `scripts/sets.py` and draw it:

```sh
uv run scripts/chart.py visor-130-700us-dvr-on-ntsc-pal
```

`ingest.py` also writes `inventory.json`, which `finalize.py` needs. When the clips are already in the
footage folder, give that folder as both `CARD_DIR` and `FOOTAGE_DIR`.

Results in `out/<run>/`:

| File | Contents |
| --- | --- |
| `phase-summary.csv` | one line per set: median, percentiles, fitted onset |
| `phase-clips.csv` | the same per clip |
| `phase-events.csv` | every counted flip |
| `event-counts.csv` | how many flips were left out, and why |
| `uncorrected/` | the summary without the correction for clipped whites |
| `reference/<clip>/` | `latency.py`'s output; `check.png` shows which bar was taken for which |

## Files

| File | Purpose |
| --- | --- |
| `latency.py` | finds and follows both bars and times each flip; the other scripts build on it |
| `scripts/sets.py` | the runs and charts; the only file to edit for a new run |
| `scripts/run_latency.py` | `latency.py` for one clip, telling eyepiece and monitor apart by their side of the shot |
| `scripts/generic.py` | the timing: fits the panel's and the monitor's refresh clocks, NTSC or PAL |
| `scripts/kappa2.py` | how much the camera clipped the white of goggles with a dark strip |
| `scripts/screen.py` | what the rules for leaving out flips change |

`latency.py` also works alone on any clip or folder (`uv run latency.py VIDEO`) and at other frame rates. On
its own it drops stretches where the goggle is less than 6 ms behind, and it can time almost no flips of PAL
goggles; the scripts handle both.

## License

[MIT](LICENSE)
