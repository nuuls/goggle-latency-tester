"""The filmed runs and the charts made from them. This is the only file to edit for a new run:
add an entry to RUNS, and one to CHARTS for the shareable chart.

A run is a folder below out/ with one or more sets, a set being the clips of one goggle in one state.
  period  camera frames per panel refresh at 959.04 fps: 16 for NTSC, 19.18 for PAL
  kind    'strobe': the panel lights up in 4 flashes per refresh (G3, HDZero)
          'gap': lit all the time except for a dark strip that rolls down the picture (HDO2, Orqa)
  kappa   how much larger the true black-to-white swing is than the recorded one, because the camera
          clipped the white (kappa2.py measures it); 1 = not clipped

  uv run scripts/sets.py RUN     # print the run's clip names
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out'
PERIOD = {'NTSC': 16.0, 'PAL': 19.1808}


def _s(key, name, device, mode, first, last, kind='strobe', kappa=1.0):
    """first, last: clip numbers, both included (7713 = GX017713)."""
    return dict(key=key, name=name, device=device, mode=mode, clips=[f'GX01{n}' for n in range(first, last + 1)],
                period=PERIOD[mode], kind=kind, kappa=kappa)


RUNS = {
    '3pct-GX017713-GX017760': [
        _s('g3-ntsc', 'G3 Final 600 µs · NTSC · DVR on', 'G3', 'NTSC', 7713, 7721),
        _s('hdo2-ntsc', 'Fatshark HDO2 · NTSC', 'HDO2', 'NTSC', 7722, 7729, 'gap', 1.33),
        _s('orqa-ntsc', 'Orqa · NTSC', 'Orqa', 'NTSC', 7730, 7737, 'gap'),
        _s('hdzero-ntsc', 'HDZero v1 · NTSC', 'HDZero v1', 'NTSC', 7738, 7744),
        # kappa2.py's estimate scatters here (0.97-1.57 per clip); the white level of the NTSC set gives 1.28
        _s('hdo2-pal', 'Fatshark HDO2 · PAL', 'HDO2', 'PAL', 7745, 7752, 'gap', 1.25),
        _s('g3-pal', 'G3 Final 600 µs · PAL · DVR on', 'G3', 'PAL', 7753, 7760)],
    'ntsc-3pct-GX017765-GX017800': [
        _s('500-nodvr', '500 µs, no recording', 'G3', 'NTSC', 7765, 7774),
        _s('700-nodvr', '700 µs, no recording', 'G3', 'NTSC', 7776, 7783),
        _s('700-dvr', '700 µs, recording', 'G3', 'NTSC', 7785, 7792),
        _s('600-dvr', '600 µs, recording', 'G3', 'NTSC', 7794, 7800)],
    '3pct-GX017801-GX017817': [
        _s('700-dvr-ntsc', 'Visor 0.3.130 · 700 µs · DVR on · NTSC', 'G3', 'NTSC', 7801, 7809),
        _s('700-dvr-pal', 'Visor 0.3.130 · 700 µs · DVR on · PAL', 'G3', 'PAL', 7810, 7817)],
}

# chart name -> the run folder it is saved in, the text at the top right, the first column's header, the rows
# (run, set key, label, colour) and a footnote. Rows may come from different runs. A run whose files have no
# 'set' column (one set only) is addressed with the key 'release'.
_A, _B, _C = '3pct-GX017713-GX017760', 'ntsc-3pct-GX017765-GX017800', '3pct-GX017801-GX017817'
CHARTS = {
    'goggle-latency-comparison': dict(
        run=_A, subtitle='Analog · 3% brightness threshold', column='Goggles / video standard', footnote='',
        rows=[(_A, 'g3-ntsc', 'G3 Final 600 µs · NTSC · DVR on', '#61B9FF'), (_A, 'hdo2-ntsc', 'Fatshark HDO2 · NTSC', '#ffbf44'),
              (_A, 'orqa-ntsc', 'Orqa · NTSC', '#F48BC3'), (_A, 'hdzero-ntsc', 'HDZero v1 · NTSC', '#A4DE6A'),
              (_A, 'hdo2-pal', 'Fatshark HDO2 · PAL', '#ffbf44'), (_A, 'g3-pal', 'G3 Final 600 µs · PAL · DVR on', '#61B9FF')]),
    # 0.3.120 with DVR off stands in for the stable release 0.3.122, which was never filmed
    'goggles-vs-visor-120-130': dict(
        run=_B, subtitle='Analog NTSC · 3% brightness threshold', column='Goggles',
        footnote='Visor on DJI Goggles 3. The 0.3.130 row was filmed with a pre-release build.',
        rows=[(_A, 'hdo2-ntsc', 'Fatshark HDO2', '#ffbf44'), (_A, 'hdzero-ntsc', 'HDZero v1', '#A4DE6A'),
              (_A, 'orqa-ntsc', 'Orqa', '#F48BC3'),
              ('ntsc-3pct-GX010042-GX010046', 'release', 'Visor 0.3.120 · DVR off', '#61B9FF'),
              (_B, '700-dvr', 'Visor 0.3.130 · 700 µs · DVR on', '#FF7A5C')]),
    'visor-130-700us-dvr-on-ntsc-pal': dict(
        run=_C, subtitle='700 µs · DVR on · 3% brightness threshold', column='Goggles / video standard', footnote='',
        rows=[(_C, '700-dvr-ntsc', 'Visor 0.3.130 · NTSC', '#FF7A5C'), (_C, '700-dvr-pal', 'Visor 0.3.130 · PAL', '#61B9FF')]),
}


def pick(table, name):
    """table[name], or stop with the names there are."""
    if name not in table:
        sys.exit(f"{name!r} is not in scripts/sets.py; it has: {', '.join(table)}")
    return table[name]


def args(usage, least):
    """The command line's arguments; stops with the usage line when there are fewer than `least`."""
    if len(sys.argv) - 1 < least:
        sys.exit(f'usage: uv run scripts/{Path(sys.argv[0]).name} {usage}')
    return sys.argv[1:]


if __name__ == '__main__':
    for S in pick(RUNS, args('RUN', 1)[0]):
        print(*S['clips'], sep='\n')
