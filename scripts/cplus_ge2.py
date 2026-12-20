"""Gate GE2 and the EOU-cap rule (protocol section 8, Appendix B). Training seeds only.

  python scripts/cplus_ge2.py results/cplus/prep_ge2_cap6 results/cplus/prep_cap8

GE2: every non-timing column of the C+ code run at cap 6 equals results/v3_events/full_train (seeds 0-2).
Cap check: the cap-8 run equals the cap-6 run on every non-timing, non-EOU column; on episodes with
EOU_branches <= 64 the EOU values and coverage equal the cap-6 run (so the cap-6 subset of a cap-8 run is exact).
Rule: cap 8 if T8 <= 2 * T6 (runtime_s in metadata.json of the two runs), else 6.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']


def timing_col(c):
  return c.endswith('_ms') or c in ('runtime_s', 'ms') or c.endswith('_ms_max') or 'time' in c


def compare(a, b, keys, skip=()):
  cols = [c for c in a.columns if c in b.columns and not timing_col(c) and c not in skip]
  a = a.sort_values(keys).reset_index(drop=True)[cols]; b = b.sort_values(keys).reset_index(drop=True)[cols]
  if len(a) != len(b):
    return dict(equal=False, reason=f'rows {len(a)} vs {len(b)}')
  bad = []
  for c in cols:
    x, y = a[c], b[c]
    if x.dtype.kind in 'fc' or y.dtype.kind in 'fc':
      eq = np.isclose(x.astype(float), y.astype(float), rtol=0, atol=1e-9, equal_nan=True)
    else:
      eq = (x.astype(str) == y.astype(str)).values
    if not eq.all():
      bad.append([c, int((~eq).sum())])
  return dict(equal=not bad, columns_compared=len(cols), mismatched_columns=bad, rows=len(a))


def main():
  d6, d8 = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
  ref = os.path.join(BASE, 'results', 'v3_events', 'full_train')
  out = {}
  r_ev = pd.read_csv(os.path.join(ref, 'events.csv'), low_memory=False)
  r_ep = pd.read_csv(os.path.join(ref, 'episodes.csv'), low_memory=False)
  r_ev = r_ev[r_ev['seed'].isin([0, 1, 2])]; r_ep = r_ep[r_ep['seed'].isin([0, 1, 2])]
  e6 = pd.read_csv(os.path.join(d6, 'events.csv'), low_memory=False)
  p6 = pd.read_csv(os.path.join(d6, 'episodes.csv'), low_memory=False)
  out['GE2_events'] = compare(e6, r_ev, KEY + ['event_idx'])
  out['GE2_episodes'] = compare(p6, r_ep, KEY)
  out['GE2_pass'] = out['GE2_events']['equal'] and out['GE2_episodes']['equal']
  m6 = json.load(open(os.path.join(d6, 'metadata.json')))
  out['T6_s'] = m6['runtime_s']
  if d8:
    e8 = pd.read_csv(os.path.join(d8, 'events.csv'), low_memory=False)
    p8 = pd.read_csv(os.path.join(d8, 'episodes.csv'), low_memory=False)
    m8 = json.load(open(os.path.join(d8, 'metadata.json')))
    eou = ['EOU_total_edges', 'EOU_branches', 'EOU_covered']
    out['cap8_vs_cap6_events'] = compare(e8, e6, KEY + ['event_idx'])
    out['cap8_vs_cap6_episodes_non_EOU'] = compare(p8, p6, KEY, skip=eou)
    j = p8.merge(p6[KEY + eou], on=KEY, suffixes=('_8', '_6'))
    sub = j['EOU_branches_8'] <= 64
    cov6_from8 = (j['EOU_covered_8'] == 1) & sub
    out['cap6_subset_exact'] = dict(
      coverage_equal=bool((cov6_from8 == (j['EOU_covered_6'] == 1)).all()),
      eou_equal_on_subset=bool(np.allclose(j.loc[cov6_from8, 'EOU_total_edges_8'], j.loc[cov6_from8, 'EOU_total_edges_6'])),
      covered_cap6=int((j['EOU_covered_6'] == 1).sum()), covered_cap8=int((j['EOU_covered_8'] == 1).sum()),
      episodes_with_events=int((j['EOU_covered_6'].notna()).sum()))
    out['T8_s'] = m8['runtime_s']
    out['ratio_T8_T6'] = m8['runtime_s'] / m6['runtime_s']
    out['eo_cap_chosen'] = 8 if m8['runtime_s'] <= 2 * m6['runtime_s'] else 6
    out['same_resources'] = dict(workers_6=m6.get('workers'), workers_8=m8.get('workers'),
                                 note='both runs: same machine, 7 workers, run back to back with no other script of mine')
  p = os.path.join(BASE, 'results', 'cplus', 'prep_ge2_eocap.json')
  json.dump(out, open(p, 'w'), indent=1)
  print(json.dumps(out, indent=1))


if __name__ == '__main__':
  main()
