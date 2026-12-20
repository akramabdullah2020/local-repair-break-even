"""Phase C+ (planning only): inventory of local Moving AI maps for the E1 external holdout.

Reads every results table that has a map_name column (v2, v3, pilots, closed loop, resources), the local
map files, and reports per file: SHA-256 of the file, SHA-256 of the parsed occupancy grid (content hash),
whether the file name was ever used, and exact-duplicate grids. Street maps of the same city at 256/512/1024
are the same source at different resolutions and are flagged as NOT independent of each other.
Also lists the generated-map seeds already used. The original planning run wrote results/v3_cplus_checks/e1_inventory.json;\nthe extended version (C+ decisions section 1) writes results/cplus/e1_inventory_full.json and leaves that file untouched.
Nothing is run, nothing is modified.
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from src.movingai import load_map, FAMILIES  # noqa: E402


def grid_sha(g):
  return hashlib.sha256(np.ascontiguousarray(g, np.int8).tobytes() + str(g.shape).encode()).hexdigest()


def sha(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    h.update(f.read())
  return h.hexdigest()


def _rel(p):
  return os.path.relpath(p, BASE).replace('\\', '/')


def scan_tables():
  """C+ extension (decisions section 1): every CSV under results/ (with or without map_name), every
  metadata.json, unreadable files logged. Seeds are collected per map_type from any table with a seed column."""
  used = {}; seeds = {}; unreadable = []; tables = []
  for p in sorted(glob.glob(os.path.join(BASE, 'results', '**', '*.csv'), recursive=True)):
    rel = _rel(p)
    if rel.startswith('results/cplus/'):
      continue                                    # C+ outputs are not prior use
    try:
      cols = list(pd.read_csv(p, nrows=0).columns)
    except Exception as e:
      unreadable.append(dict(file=rel, error=repr(e)[:200])); continue
    use = [c for c in ['map_type', 'map_name', 'seed'] if c in cols]
    tables.append(dict(file=rel, has_map_name='map_name' in cols, has_seed='seed' in cols, has_map_type='map_type' in cols))
    if not use:
      continue
    try:
      d = pd.read_csv(p, usecols=use)
    except Exception as e:
      unreadable.append(dict(file=rel, error=repr(e)[:200])); continue
    if 'map_name' in d:
      for n in d['map_name'].dropna().unique():
        used.setdefault(os.path.basename(str(n).replace('\\', '/')), set()).add(rel)
    if 'seed' in d:
      mts = d['map_type'] if 'map_type' in d else pd.Series(['<no map_type>'] * len(d))
      for mt, s in d.groupby(mts)['seed']:
        seeds.setdefault(str(mt), set()).update(int(x) for x in s.dropna().unique())
  metas = []
  for p in sorted(glob.glob(os.path.join(BASE, 'results', '**', 'metadata.json'), recursive=True)):
    rel = _rel(p)
    try:
      m = json.load(open(p, encoding='utf-8'))
    except Exception as e:
      unreadable.append(dict(file=rel, error=repr(e)[:200])); continue
    s = m.get('seeds')
    metas.append(dict(file=rel, seeds=s, families=m.get('families'), split=m.get('split'),
                      options=m.get('options')))
    if isinstance(s, list):
      seeds.setdefault('<metadata.json>', set()).update(int(x) for x in s)
  return used, seeds, unreadable, tables, metas


def main():
  used, seeds, unreadable, tables, metas = scan_tables()
  files = []
  for d in sorted(glob.glob(os.path.join(BASE, 'data', 'movingai', '*'))):
    sub = os.path.basename(d)
    if not os.path.isdir(d) or sub.startswith('_'):
      continue
    for p in sorted(glob.glob(os.path.join(d, '*.map'))):
      b = os.path.basename(p)
      try:
        g = load_map(p).grid
      except Exception as e:
        unreadable.append(dict(file=_rel(p), error=repr(e)[:200])); continue
      fam = None
      for k, (s, pre) in FAMILIES.items():
        if s == sub and ((pre and b.startswith(pre)) or (pre is None and b.endswith('_256.map'))):
          fam = k
      m = re.match(r'(.+)_(\d+)\.map$', b) if sub == 'street' else None
      files.append(dict(file=f'{sub}/{b}', folder=sub, family_in_study=fam,
                        prefix=(m.group(1) if m else re.sub(r'[-_]\d+\.map$', '', b)),
                        resolution=(int(m.group(2)) if m else None), shape=list(g.shape),
                        sha256_file=sha(p), sha256_grid=grid_sha(g),
                        used=b in used, used_in=sorted(used.get(b, []))))
  df = pd.DataFrame(files)
  dup = df[df.duplicated('sha256_grid', keep=False)]
  grp = df['folder'] + ':' + np.where(df['resolution'].notna(), 'street_' + df['resolution'].astype('Int64').astype(str),
                                       np.where(df['folder'].isin(['maze', 'room', 'street']), df['prefix'], df['folder']))
  summ = {}
  for k, g in df.assign(grp=grp).groupby('grp'):
    summ[k] = dict(files=int(len(g)), used=int(g['used'].sum()), unused=int((~g['used']).sum()),
                   family_in_study=sorted(set(x for x in g['family_in_study'] if x)))
  unknown_used = sorted(set(used) - set(os.path.basename(f) for f in df['file']) - {'random', 'rooms'})
  out = dict(
    note='C+ inventory (extended per decisions section 1). Identity by name and by exact grid hash; geometric '
         'near-duplicates are checked in scripts/build_e1_manifest.py. Not an independence certificate on its own.',
    groups=summ, exact_duplicate_grids=dup[['file', 'sha256_grid']].to_dict(orient='records'),
    used_names_without_local_file=unknown_used,
    seeds_used_by_map_type={k: sorted(v) for k, v in seeds.items()},
    unreadable=unreadable, tables_scanned=tables, metadata_scanned=metas,
    files=df.to_dict(orient='records'))
  os.makedirs(os.path.join(BASE, 'results', 'cplus'), exist_ok=True)
  with open(os.path.join(BASE, 'results', 'cplus', 'e1_inventory_full.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(dict(groups=summ, n_dup=len(dup), unreadable=len(unreadable), tables=len(tables), metas=len(metas),
                        unknown_used=unknown_used,
                        seeds={k: [min(v), max(v), len(v)] for k, v in seeds.items() if v}), indent=1))


if __name__ == '__main__':
  main()
