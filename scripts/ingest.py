"""Copy a run's clips from the SD card to the footage folder, verify them by SHA-256 and write the run's inventory.json.
Clips that are already there are only verified; nothing is overwritten or deleted.

  uv run scripts/ingest.py RUN CARD_DIR FOOTAGE_DIR
"""
from pathlib import Path
import hashlib, json, os, subprocess, tempfile
from datetime import datetime
from zoneinfo import ZoneInfo
from sets import OUT, RUNS, args, pick

run, card, dest = args('RUN CARD_DIR FOOTAGE_DIR', 3)[:3]
card, dest = Path(card), Path(dest)
out = OUT / run / 'inventory.json'
files = [card / f'{c}.MP4' for S in pick(RUNS, run) for c in S['clips']]
assert all(f.is_file() for f in files)
records = []
for f in files:
    p = dest / f.name
    if p.exists():
        with f.open('rb') as src:
            h = hashlib.file_digest(src, 'sha256')
    else:
        h = hashlib.sha256()
        with f.open('rb') as src, tempfile.NamedTemporaryFile(dir=dest, prefix='.' + f.name + '.') as tmp:
            while chunk := src.read(4 * 1024 * 1024):
                h.update(chunk)
                tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, p)
    with p.open('rb') as inp:
        assert hashlib.file_digest(inp, 'sha256').hexdigest() == h.hexdigest(), f.name
    assert p.stat().st_size == f.stat().st_size
    probe = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,color_range,r_frame_rate,avg_frame_rate,time_base,duration,nb_frames'
        ':format_tags=creation_time', '-of', 'json', str(p)]))
    v, = probe['streams']
    utc = probe['format']['tags']['creation_time']
    local = datetime.fromisoformat(utc).astimezone(ZoneInfo('Europe/Berlin')).isoformat()
    records.append(dict(name=f.name, size=p.stat().st_size, sha256=h.hexdigest(), **v,
                        creation_time=utc, local_time=local))
    print('SHA-256 matches', p.name, local, flush=True)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(records, indent=2) + '\n')
print('done', len(records))
