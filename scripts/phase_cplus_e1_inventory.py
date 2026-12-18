"""Phase C+ (planning only): inventory of local Moving AI maps for the E1 external holdout.

Reads every results table that has a map_name column (v2, v3, pilots, closed loop, resources), the local
map files, and reports per file: SHA-256 of the file, SHA-256 of the parsed occupancy grid (content hash),
whether the file name was ever used, and exact-duplicate grids. Street maps of the same city at 256/512/1024
are the same source at different resolutions and are flagged as NOT independent of each other.
Also lists the generated-map seeds already used. Writes results/v3_cplus_checks/e1_inventory.json.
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


def sha(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    h.update(f.read())
  return h.hexdigest()


def main():
  used = {}; seeds = {}
  for p in glob.glob(os.path.join(BASE, 'results', '**', '*.csv'), recursive=True):
    try:
      cols = pd.read_csv(p, nrows=0).columns
    except Exception:
      continue
    if 'map_name' not in cols:
      continue
    use = [c for c in ['map_type', 'map_name', 'seed'] if c in cols]
    d = pd.read_csv(p, usecols=use)
    rel = os.path.relpath(p, BASE).replace('\\', '/')
    for n in d['map_name'].dropna().unique():
      used.setdefault(str(n), set()).add(rel)
    if 'seed' in d and 'map_type' in d:
      for mt in ['random', 'rooms']:
        s = d.loc[d['map_type'] == mt, 'seed'].dropna().unique()
        if len(s):
          seeds.setdefault(mt, set()).update(int(x) for x in s)
  files = []
  for sub in ['maze', 'room', 'street']:
    for p in sorted(glob.glob(os.path.join(BASE, 'data', 'movingai', sub, '*.map'))):
      g = load_map(p).grid
      fam = None
      b = os.path.basename(p)
      for k, (s, pre) in FAMILIES.items():
        if s == sub and ((pre and b.startswith(pre)) or (pre is None and b.endswith('_256.map'))):
          fam = k
      m = re.match(r'(.+)_(\d+)\.map$', b) if sub == 'street' else None
      files.append(dict(file=f'{sub}/{b}', family_in_study=fam,
                        prefix=(m.group(1) if m else re.sub(r'[-_]\d+\.map$', '', b)),
                        resolution=(int(m.group(2)) if m else None), shape=list(g.shape),
                        sha256_file=sha(p), sha256_grid=hashlib.sha256(np.ascontiguousarray(g, np.int8).tobytes()
                                                                        + str(g.shape).encode()).hexdigest(),
                        used=b in used, used_in=sorted(used.get(b, []))))
  df = pd.DataFrame(files)
  dup = df[df.duplicated('sha256_grid', keep=False)]
  summ = {}
  for (sub_prefix), g in df.assign(grp=df['file'].str.split('/').str[0] + ':' +
                                   np.where(df['resolution'].notna(), 'street_' + df['resolution'].astype('Int64').astype(str),
                                            df['prefix'])).groupby('grp'):
    summ[sub_prefix] = dict(files=int(len(g)), used=int(g['used'].sum()), unused=int((~g['used']).sum()),
                            family_in_study=sorted(set(x for x in g['family_in_study'] if x)))
  street_cities_used = sorted(set(df.loc[(df['resolution'] == 256) & df['used'], 'prefix']))
  out = dict(
    note='planning inventory only; E1 lists are NOT frozen here',
    groups=summ, exact_duplicate_grids=dup[['file', 'sha256_grid']].to_dict(orient='records'),
    street_cities_used_at_256=street_cities_used,
    street_independence=('512/1024 street files are the same cities as the 256 files: same source, not '
                         'independent; excluded from E1 unless the city itself was never used'),
    generated_seeds_used={k: sorted(v) for k, v in seeds.items()},
    files=df.to_dict(orient='records'))
  os.makedirs(os.path.join(BASE, 'results', 'v3_cplus_checks'), exist_ok=True)
  with open(os.path.join(BASE, 'results', 'v3_cplus_checks', 'e1_inventory.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(dict(groups=summ, n_dup=len(dup), seeds={k: [min(v), max(v), len(v)] for k, v in seeds.items()},
                        street_cities_used=len(street_cities_used)), indent=1))


if __name__ == '__main__':
  main()
