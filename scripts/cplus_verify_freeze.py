"""Pre-run check (E1 approval, 2026-12-19): recompute every SHA-256 recorded in results/cplus/freeze_manifest.json
and compare. Covers the frozen protocols (and that the working Arabic protocol equals the frozen reference), code
(tracked and untracked), preparatory scripts, inputs (E1 manifest, MF tables, predictor), gate results, all 88 map
files, git HEAD and the hash of `git diff HEAD`. Also lists code files that exist now but are not in the freeze record.
Exit code 1 on any mismatch. Writes results/cplus/e1_preflight_verify.json.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECT = dict(protocol_ar='c305665da0bd52edb3f924ed19a63338c7a2089ff6c07caf67fb66ddb1281630',
              manifest_csv='99bfaf772394696cb01a19293216948da488486bdb878028959c1ee23baa82ae')


def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


def main():
  F = json.load(open(os.path.join(BASE, 'results', 'cplus', 'freeze_manifest.json'), encoding='utf-8'))
  bad, n = [], 0
  fz = os.path.join(BASE, 'docs', 'protocol_frozen')
  for name, h in F['protocols'].items():
    n += 1
    if sha(os.path.join(fz, name)) != h:
      bad.append(('protocol', name))
  ar = F['protocols']['Phase_CPlus_Protocol_v2_frozen_AR.md']
  if ar != EXPECT['protocol_ar'] or sha(os.path.join(BASE, 'docs', 'Phase_CPlus_Experimental_Protocol.md')) != ar:
    bad.append(('protocol', 'working Arabic protocol differs from frozen reference c305665d'))
  if sha(os.path.join(BASE, 'docs', 'Phase_CPlus_Experimental_Protocol_EN.md')) != F['protocols']['Phase_CPlus_Protocol_v2_frozen_EN.md']:
    bad.append(('protocol', 'working English protocol differs from frozen copy'))
  for sec in ['code', 'prep_scripts', 'inputs', 'gate_results']:
    for p, h in F[sec].items():
      n += 1
      fp = os.path.join(BASE, p)
      if not os.path.isfile(fp) or sha(fp) != h:
        bad.append((sec, p))
  for mf, h in F['map_files'].items():
    n += 1
    if sha(os.path.join(BASE, 'data', 'movingai', mf)) != h:
      bad.append(('map', mf))
  if F['inputs']['results/cplus/e1_manifest_episodes.csv'] != EXPECT['manifest_csv']:
    bad.append(('inputs', 'manifest hash is not 99bfaf77'))
  head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE, capture_output=True).stdout.decode().strip()
  diff = hashlib.sha256(subprocess.run(['git', 'diff', 'HEAD'], cwd=BASE, capture_output=True).stdout).hexdigest()
  if head != F['git_head']:
    bad.append(('git', 'HEAD'))
  if diff != F['git_diff_head_sha256']:
    bad.append(('git', 'diff HEAD'))
  now_code = set(os.path.relpath(p, BASE).replace('\\', '/') for p in
                 glob.glob(os.path.join(BASE, 'src', '**', '*.py'), recursive=True)
                 + glob.glob(os.path.join(BASE, '*.py')) + glob.glob(os.path.join(BASE, 'scripts', 'cplus_*.py')))
  known = set(F['code']) | set(F['prep_scripts'])
  extra = sorted(now_code - known)
  out = dict(checked_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), hashes_checked=n,
             mismatches=bad, git_head=head, git_diff_head_sha256=diff,
             protocol_ar=ar, manifest_csv=F['inputs']['results/cplus/e1_manifest_episodes.csv'],
             files_not_in_freeze_record=extra, pass_=not bad)
  with open(os.path.join(BASE, 'results', 'cplus', 'e1_preflight_verify.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(out, indent=1))
  sys.exit(0 if not bad else 1)


if __name__ == '__main__':
  main()
