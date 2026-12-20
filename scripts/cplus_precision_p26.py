"""Addendum to scripts/cplus_precision_v3.py: the final E1 manifest has P = 26 independent sources (not 40), so the
P precision proxy is recomputed at 26 clusters with the same method (v3 held-out Moving AI clusters pooled; exploratory,
precision planning only; no E1 data). Writes results/v3_cplus_prep/precision_p26_v3.json; precision_v3.json is untouched.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, 'scripts'))
sys.path.insert(0, BASE)
import cplus_precision_v3 as pv  # noqa: E402


def main():
  rng = np.random.default_rng(20261219)
  ev = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'events.csv'))
  eps = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'episodes.csv'))
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  c = pv.v3_policy_costs(ev); ep = pv.episode_table(ev, c)
  rep = np.array([pv.decide(ch, 'MF_OBS_DSTAR', dict(size=s, R=r)) for s, r in zip(ep['size'], ep['R'])])
  ep['MF_OBS'] = np.where(rep, ep['AR_DSTAR'], ep['G_DSTAR'])
  ep['cl'] = pv.origin(ep); ep['gen'] = ep['map_type'].isin(pv.GENERATED)
  mai = ep[~ep['gen']]

  def tab(sub, a, b):
    return sub.groupby(['map_type', 'cl'])[[a, b]].sum().reset_index().rename(
      columns={'map_type': 'f', 'cl': 'c', a: 'a', b: 'b'}).assign(f='movingai')
  E = eps.merge(ep[pv.EP + ['ARU_DSTAR', 'OCU_DSTAR', 'cl']], on=pv.EP, how='inner', suffixes=('_x', ''))
  cov = E[(E['n_events'] > 0) & (E['EOU_covered'] == 1)].copy()
  cov['d'] = cov['OCU_DSTAR'] - cov['EOU_total_edges']
  cov = cov[~cov['map_type'].isin(pv.GENERATED)]
  m8 = cov.groupby(['map_type', 'cl'])[['d', 'ARU_DSTAR']].sum().reset_index().rename(
    columns={'map_type': 'f', 'cl': 'c', 'd': 'a', 'ARU_DSTAR': 'b'}).assign(f='movingai')
  out = dict(status='EXPLORATORY: v3 held-out data already seen; precision planning only (addendum for P = 26)',
             H9_P_26_proxy=pv.design(tab(mai, 'PRED_DSTAR', 'MF_OBS'), 26, 0.99, rng),
             H8_P_26_proxy=pv.design(m8, 26, 0.01, rng),
             H1_ratio_OCU_over_ARU_P_26_proxy=pv.design(tab(mai, 'OCU_DSTAR', 'ARU_DSTAR'), 26, 2.0, rng))
  with open(os.path.join(BASE, 'results', 'v3_cplus_prep', 'precision_p26_v3.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(out, indent=1))


if __name__ == '__main__':
  main()
