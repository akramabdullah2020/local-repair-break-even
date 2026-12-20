"""Phase C+ (decisions section 3, 'before opening E1'): precision of the E1 decision quantities, estimated by
resampling v3 HELD-OUT clusters (already-seen data: exploratory). Event-level paired protocol only.

Quantities per E1 group design
  H9   PRED_DSTAR / MF_OBS_DSTAR (MF_OBS = (size, R) table fitted on v3 training, results/cplus/choices_e2.json)
  H8   Delta_future = sum(OCU - EOU) / sum(ARU) on EOU-covered episodes (cap 6)
  H1-E 1 - sum(OCU)/sum(ARU)
Clusters: generated = (map_type, size, density, seed); Moving AI = source map. Bootstrap stratified by family.
Design sizes: G = 240 generated clusters (2 types x 4 sizes x 3 densities x 10 seeds); P = 40 maps (4 x 10);
N = 60 maps (3 x 20). v3 Moving AI maps stand in for P and N (their families differ: indicative only).
For each design we draw R_OUTER pseudo-samples of that many clusters (with replacement, stratified by family),
compute the one-sided 95% percentile upper bound with B_INNER resamples, and report the median half-width and the
share of pseudo-samples whose bound falls below the margin (H9: 0.99; H8: 0.01).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
from analyze_v3 import v3_policy_costs, episode_table, EP  # noqa: E402
from review_analyses import GENERATED  # noqa: E402
from src.mf_rules import decide  # noqa: E402

R_OUTER, B_INNER = 300, 1000


def origin(df):
  gen = df['map_type'].isin(GENERATED)
  g = df['map_type'] + '|' + df['size'].astype(str) + '|' + df['density'].astype(str) + '|' + df['seed'].astype(str)
  return np.where(gen, g, df['map_type'] + '/' + df['map_name'].astype(str))


def strat_boot(num, den, cl, fam, B, rng):
  d = pd.DataFrame({'a': num, 'b': den, 'c': cl, 'f': fam}).groupby(['f', 'c'])[['a', 'b']].sum().reset_index()
  A = np.zeros(B); D = np.zeros(B)
  for f, g in d.groupby('f'):
    a, b = g['a'].values, g['b'].values
    idx = rng.integers(0, len(a), size=(B, len(a)))
    A += a[idx].sum(1); D += b[idx].sum(1)
  return float(d['a'].sum() / d['b'].sum()), A / D


def design(clusters_tab, n_per_fam, margin, rng, R=R_OUTER, B=B_INNER):
  """clusters_tab: DataFrame f, c, a, b (cluster sums). n_per_fam: clusters per family in the design."""
  hw, below, est = [], [], []
  fams = sorted(clusters_tab['f'].unique())
  for _ in range(R):
    parts = []
    for f in fams:
      g = clusters_tab[clusters_tab['f'] == f]
      parts.append(g.iloc[rng.integers(0, len(g), size=n_per_fam)].assign(c=lambda x: np.arange(len(x)).astype(str) + f))
    s = pd.concat(parts)
    r, bt = strat_boot(s['a'].values, s['b'].values, s['c'].values, s['f'].values, B, rng)
    up = float(np.percentile(bt, 95)); lo = float(np.percentile(bt, 5))
    hw.append((up - lo) / 2); below.append(up < margin); est.append(r)
  return dict(median_half_width_90=float(np.median(hw)), share_upper_below_margin=float(np.mean(below)),
              median_estimate=float(np.median(est)), n_clusters=n_per_fam * len(fams))


def main():
  rng = np.random.default_rng(20261218)
  ev = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'events.csv'))
  eps = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'episodes.csv'))
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  c = v3_policy_costs(ev); ep = episode_table(ev, c)
  rep = np.array([decide(ch, 'MF_OBS_DSTAR', dict(size=s, R=r)) for s, r in zip(ep['size'], ep['R'])])
  ep['MF_OBS'] = np.where(rep, ep['AR_DSTAR'], ep['G_DSTAR'])
  repf = np.array([decide(ch, 'MF_OBS_FAM_DSTAR', dict(size=s, R=r, family=f)) for s, r, f in zip(ep['size'], ep['R'], ep['map_type'])])
  ep['MF_FAM'] = np.where(repf, ep['AR_DSTAR'], ep['G_DSTAR'])
  ep['cl'] = origin(ep); ep['gen'] = ep['map_type'].isin(GENERATED)
  out = {'status': 'EXPLORATORY: v3 held-out data already seen; precision planning only'}
  # point estimates on v3 (paired, event level)
  pt = {}
  for name, (a, b) in {'PRED/MF_OBS': ('PRED_DSTAR', 'MF_OBS'), 'PRED/MF_OBS_FAM': ('PRED_DSTAR', 'MF_FAM'),
                       'MF_OBS/G_DSTAR': ('MF_OBS', 'G_DSTAR'), 'PRED/G_DSTAR': ('PRED_DSTAR', 'G_DSTAR'),
                       'MF_OBS/AR_DSTAR': ('MF_OBS', 'AR_DSTAR')}.items():
    for lab, sub in [('all', ep), ('generated', ep[ep['gen']]), ('movingai', ep[~ep['gen']])]:
      r, bt = strat_boot(sub[a].values, sub[b].values, sub['cl'].values, sub['map_type'].values, 2000, rng)
      pt[f'{name}|{lab}'] = dict(ratio=r, ci95=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                                 upper95_one_sided=float(np.percentile(bt, 95)), n_clusters=int(sub['cl'].nunique()))
  out['v3_paired_estimates'] = pt
  out['mf_obs_share_repair_episodes'] = float(rep.mean())
  # cluster tables for the designs
  def tab(sub, a, b):
    return sub.groupby(['map_type', 'cl'])[[a, b]].sum().reset_index().rename(columns={'map_type': 'f', 'cl': 'c', a: 'a', b: 'b'})
  gen, mai = ep[ep['gen']], ep[~ep['gen']]
  h9 = {}
  h9['G_240'] = design(tab(gen, 'PRED_DSTAR', 'MF_OBS'), 120, 0.99, rng)
  # P / N proxies: v3 Moving AI families pooled into pseudo-families of the design size
  mt = tab(mai, 'PRED_DSTAR', 'MF_OBS').assign(f='movingai')
  h9['P_40_proxy'] = design(mt, 40, 0.99, rng)
  h9['N_60_proxy'] = design(mt, 60, 0.99, rng)
  out['H9_precision'] = h9
  # H8
  E = eps.merge(ep[EP + ['ARU_DSTAR', 'OCU_DSTAR', 'cl']], on=EP, how='inner', suffixes=('_x', ''))
  cov = E[(E['n_events'] > 0) & (E['EOU_covered'] == 1)].copy()
  cov['d'] = cov['OCU_DSTAR'] - cov['EOU_total_edges']; cov['gen'] = cov['map_type'].isin(GENERATED)
  def tab8(sub):
    return sub.groupby(['map_type', 'cl'])[['d', 'ARU_DSTAR']].sum().reset_index().rename(
      columns={'map_type': 'f', 'cl': 'c', 'd': 'a', 'ARU_DSTAR': 'b'})
  h8 = {}
  h8['G_240'] = design(tab8(cov[cov['gen']]), 120, 0.01, rng)
  m8 = tab8(cov[~cov['gen']]).assign(f='movingai')
  h8['P_40_proxy'] = design(m8, 40, 0.01, rng)
  h8['N_60_proxy'] = design(m8, 60, 0.01, rng)
  out['H8_precision'] = h8
  h1 = {}
  h1['G_240'] = design(tab(gen, 'OCU_DSTAR', 'ARU_DSTAR'), 120, 2.0, rng)
  m1 = tab(mai, 'OCU_DSTAR', 'ARU_DSTAR').assign(f='movingai')
  h1['P_40_proxy'] = design(m1, 40, 2.0, rng)
  h1['N_60_proxy'] = design(m1, 60, 2.0, rng)
  out['H1_ratio_OCU_over_ARU_precision'] = h1
  os.makedirs(os.path.join(BASE, 'results', 'cplus'), exist_ok=True)
  with open(os.path.join(BASE, 'results', 'v3_cplus_prep', 'precision_v3.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(out, indent=1))


if __name__ == '__main__':
  main()
