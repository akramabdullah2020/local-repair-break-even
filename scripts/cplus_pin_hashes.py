"""D-7: record SHA-256 of the v3 working tree (tracked diff, code files, untracked run outputs) before C+ changes.
Writes results/v3_cplus_prep/v3_pin_hashes.json. Read-only on everything else."""
import glob, hashlib, json, os, subprocess, sys
from datetime import datetime, timezone
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
  return h.hexdigest()
def git(*a):
  return subprocess.run(['git', *a], cwd=BASE, capture_output=True).stdout
code = sorted(set(glob.glob('src/**/*.py', root_dir=BASE, recursive=True) + glob.glob('scripts/*.py', root_dir=BASE)
                  + glob.glob('tests/*.py', root_dir=BASE) + ['run_events.py', 'run_closed_loop.py', 'analyze_v3.py', 'run.py']))
res = sorted(p for p in glob.glob('results/v3_*/**/*', root_dir=BASE, recursive=True) if os.path.isfile(os.path.join(BASE, p)))
out = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), head=git('rev-parse', 'HEAD').decode().strip(),
           git_diff_sha256=hashlib.sha256(git('diff', '--binary')).hexdigest(),
           git_status=git('status', '--porcelain').decode().splitlines(),
           code_files={p.replace('\\', '/'): sha(os.path.join(BASE, p)) for p in code},
           results_v3_files={p.replace('\\', '/'): sha(os.path.join(BASE, p)) for p in res},
           note='hashes recorded on 2026-12-18 at C+ preparation; they are NOT the original fingerprints of the v3 runs '
                '(those are in each run metadata.json, truncated src hash only).')
p = os.path.join(BASE, 'results', 'v3_cplus_prep', 'v3_pin_hashes.json')
json.dump(out, open(p, 'w', encoding='utf-8'), indent=1)
print(out['head'], out['git_diff_sha256'], len(out['code_files']), len(out['results_v3_files']))
