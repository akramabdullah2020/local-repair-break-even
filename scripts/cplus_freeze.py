"""Local freeze of Phase C+ before E1 (work order step 2; decision D-10).

Copies the two protocol versions (Arabic = reference version, English = matching translation) to
docs/protocol_frozen/ (private, never committed) with a SHA256SUMS file, and writes results/cplus/freeze_manifest.json
with full SHA-256 hashes of: the protocols, the E1 manifest, the MF tables, the v3 predictor and choices, the analysis
script, all code the runs import, the scripts of the preparatory work, the gate results, and every map file the
manifest names. Also records git HEAD, the hash of `git diff HEAD`, and the frozen run constants.
This is a "locally frozen protocol": nothing is uploaded or committed.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


def rel(p):
  return os.path.relpath(p, BASE).replace('\\', '/')


def git(*a):
  return subprocess.run(['git', *a], cwd=BASE, capture_output=True).stdout


def main():
  now = datetime.now(timezone.utc).isoformat(timespec='seconds')
  fz = os.path.join(BASE, 'docs', 'protocol_frozen')
  os.makedirs(fz, exist_ok=True)
  prot = {'Phase_CPlus_Protocol_v2_frozen_AR.md': 'docs/Phase_CPlus_Experimental_Protocol.md',
          'Phase_CPlus_Protocol_v2_frozen_EN.md': 'docs/Phase_CPlus_Experimental_Protocol_EN.md'}
  sums = []
  for dst, src in prot.items():
    shutil.copyfile(os.path.join(BASE, src), os.path.join(fz, dst))
    assert sha(os.path.join(fz, dst)) == sha(os.path.join(BASE, src))
    sums.append(f'{sha(os.path.join(fz, dst))}  {dst}')
  with open(os.path.join(fz, 'cplus_SHA256SUMS.txt'), 'w', encoding='utf-8', newline='\n') as f:
    f.write(f'# Phase C+ locally frozen protocol, {now}. Reference version: Arabic (AR). English: matching translation.\n')
    f.write('\n'.join(sums) + '\n')

  def hashes(paths):
    return {rel(p): sha(p) for p in sorted(set(paths)) if os.path.isfile(p)}

  J = lambda *a: os.path.join(BASE, *a)  # noqa: E731
  code = (glob.glob(J('src', '**', '*.py'), recursive=True)
          + [J(f) for f in ['run.py', 'run_events.py', 'run_closed_loop.py', 'analyze_cplus.py', 'analyze_v3.py']]
          + glob.glob(J('tests', '*.py')))
  prep_scripts = [J('scripts', f) for f in ['build_e1_manifest.py', 'fit_cplus.py', 'phase_cplus_e1_inventory.py']] \
      + glob.glob(J('scripts', 'cplus_*.py'))
  inputs = [J('results', 'cplus', f) for f in ['e1_manifest.json', 'e1_manifest_episodes.csv', 'e1_map_audit.csv',
                                               'choices_e2.json']] \
      + [J('results', 'v3_events', f) for f in ['predictor.pkl', 'choices.json']] \
      + [J('results', 'v3_events', 'full_train', f) for f in ['events.csv', 'episodes.csv']]
  gates = [J('results', 'cplus', f) for f in ['e1_inventory_full.json', 'prep_ge2_eocap.json', 'prep_eou_coverage.json',
                                              'prep_ge5_e2.json']] \
      + glob.glob(J('results', 'v3_cplus_prep', '*.json')) + glob.glob(J('results', 'v3_cplus_checks', '*.json'))
  m = pd.read_csv(J('results', 'cplus', 'e1_manifest_episodes.csv'))
  maps = {}
  for mf in sorted(m['map_file'].dropna().unique()):
    p = J('data', 'movingai', mf)
    if not os.path.isfile(p):
      raise SystemExit(f'map file missing: {mf}')
    maps[mf] = sha(p)
  import analyze_cplus as ac
  diff = git('diff', 'HEAD')
  out = dict(
    created_utc=now, status='locally frozen protocol (D-10); nothing committed or uploaded',
    reference_protocol='Arabic', protocols={dst: sha(os.path.join(fz, dst)) for dst in prot},
    git_head=git('rev-parse', 'HEAD').decode().strip(), git_diff_head_sha256=hashlib.sha256(diff).hexdigest(),
    git_status_porcelain=git('status', '--porcelain').decode(errors='replace').splitlines(),
    constants=dict(eo_cap=8, order_seed=20261219, workers=7, B_test=ac.B_TEST, B_desc=ac.B_DESC, seeds=ac.SEED,
                   group_index=ac.GROUP_IDX, margin=0.01, sensitivity_margins=ac.SENS,
                   e1_episodes=int(len(m)), e1_groups=m['group'].value_counts().to_dict(),
                   closed_loop_runs=int(len(m)) * 15),
    code=hashes(code), prep_scripts=hashes(prep_scripts), inputs=hashes(inputs), gate_results=hashes(gates),
    map_files=maps, n_map_files=len(maps))
  with open(J('results', 'cplus', 'freeze_manifest.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps({k: out[k] for k in ['created_utc', 'protocols', 'git_head', 'git_diff_head_sha256', 'n_map_files']},
                   indent=1))
  print('code files', len(out['code']), 'inputs', len(out['inputs']), 'gates', len(out['gate_results']))


if __name__ == '__main__':
  main()
