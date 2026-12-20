"""Extract only '.map' members of the approved Moving AI archives (D-2) into data/movingai/<family>/.
Flat names; members with unsafe or non-ASCII names are rejected and logged. Run with python -I."""
import hashlib, json, os, re, sys, zipfile
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(BASE, 'data', 'movingai', '_dl')
log = {}
for fam in sys.argv[1:]:
  z = os.path.join(DL, f'{fam}-map.zip'); out = os.path.join(BASE, 'data', 'movingai', fam); os.makedirs(out, exist_ok=True)
  sha = hashlib.sha256(open(z, 'rb').read()).hexdigest(); ok, bad = 0, []
  with zipfile.ZipFile(z) as zf:
    for info in zf.infolist():
      b = os.path.basename(info.filename)
      if info.is_dir():
        continue
      if not b.endswith('.map'):
        bad.append(['not_map', info.filename]); continue
      if not re.fullmatch(r'[A-Za-z0-9_.\-]+', b) or info.file_size > 20_000_000:
        bad.append(['unsafe_name_or_size', info.filename]); continue
      with zf.open(info) as s, open(os.path.join(out, b), 'wb') as d:
        d.write(s.read())
      ok += 1
  log[fam] = dict(archive_sha256=sha, extracted=ok, skipped=bad)
json.dump(log, open(os.path.join(BASE, 'results', 'v3_cplus_prep', 'extract_log.json'), 'w'), indent=1)
print({k: (v['extracted'], len(v['skipped'])) for k, v in log.items()})
