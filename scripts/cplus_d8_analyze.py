"""Phase C+ D-8 analysis (frozen before any measurement; see results/cplus/d8/d8_config.json).

Inputs (written by run_closed_loop.py):
  timing_single/episodes.csv  384 episodes x 15 policies, 1 worker, rep 0
  timing_reps/episodes.csv    128 episodes x 15 policies x 3 reps, 1 worker, --order-per-rep
  memory/episodes.csv         512 episodes x 15 policies, 7 workers, tracemalloc (no timing use)

Timing value per (episode, policy) = wall_s of the single run, or the MEDIAN of the 3 repetitions.
Repetitions measure dispersion and order effects; they are not independent episodes.

H9b (outside Holm, no 1% margin): per group G/P/N, theta_t = sum ms PRED_DSTAR / sum ms MF_OBS_DSTAR,
95% percentile CI from a family-stratified cluster bootstrap (cluster = source_id), B = 10,000.
No p-value and no decision against a margin.

Weighting: the D-8 sample has 64 episodes per family (equal family weights inside each group). That is NOT the
E1 episode distribution. The primary H9b ratio is the balanced-sample ratio. A secondary, descriptive ratio
reweights each family to its E1 episode share (weight = E1 episodes of the family / 64).

Memory: tracemalloc peak of Python-tracked allocations per (episode, policy) relative to the traced level at
the start of the policy run; descriptive only (median, p95, max per group and policy).

Usage: python scripts/cplus_d8_analyze.py [--root results/cplus/d8] [--out results/cplus/d8/analysis]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

B = 10_000
SEED_H9B, SEED_DESC = 2026122001, 2026122002
GROUPS = ['G', 'P', 'N']
NUM, DEN = 'PRED_DSTAR', 'MF_OBS_DSTAR'
E1_MANIFEST = 'results/cplus/e1_manifest_episodes.csv'
N_POL = 15


def boot_ratio(df, num, den, w, seed, b=B):
  """Family-stratified cluster bootstrap of sum(w*num)/sum(w*den); clusters = source_id."""
  cs = df.assign(_n=df[num] * df[w], _d=df[den] * df[w]).groupby(['family', 'source_id'])[['_n', '_d']].sum()
  cs = cs.reset_index()
  rng = np.random.default_rng(seed)
  A = np.zeros(b); D = np.zeros(b)
  for _, g in cs.groupby('family'):
    a, d = g['_n'].values, g['_d'].values
    idx = rng.integers(0, len(a), size=(b, len(a)))
    A += a[idx].sum(1); D += d[idx].sum(1)
  draws = A / D
  return dict(point=float(cs['_n'].sum() / cs['_d'].sum()),
              ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
              n_clusters=int(len(cs)), B=b)


def load_timing(root):
  s = pd.read_csv(os.path.join(root, 'timing_single', 'episodes.csv'), keep_default_na=False)
  r = pd.read_csv(os.path.join(root, 'timing_reps', 'episodes.csv'), keep_default_na=False)
  for d in (s, r):
    assert (d['built'] == 1).all()
  assert s['episode_key'].nunique() == 384 and len(s) == 384 * N_POL, (s['episode_key'].nunique(), len(s))
  assert r['episode_key'].nunique() == 128 and len(r) == 128 * N_POL * 3, (r['episode_key'].nunique(), len(r))
  assert not set(s['episode_key']) & set(r['episode_key'])
  assert r.groupby(['episode_key', 'policy'])['rep'].nunique().eq(3).all()
  keys = ['group', 'family', 'source_id', 'episode_key', 'size', 'R', 'blockage', 'policy']
  rm = r.groupby(keys, as_index=False)['wall_s'].median()
  t = pd.concat([s[keys + ['wall_s']], rm], ignore_index=True)
  t['ms'] = 1000.0 * t['wall_s']
  return t, r


def rep_diagnostics(r):
  """Dispersion of the 3 repetitions and the effect of the position in the policy order."""
  g = r.groupby(['episode_key', 'policy'])['wall_s']
  cv = (g.std(ddof=0) / g.mean()).replace([np.inf], np.nan)
  rr = r.copy()
  rr['lrel'] = np.log(rr['wall_s'] / rr.groupby(['episode_key', 'policy'])['wall_s'].transform('median'))
  pos = np.exp(rr.groupby('order_pos')['lrel'].mean())   # geometric mean of time / own median, by order position
  orders = r.groupby(['episode_key', 'rep'])[['order_pos', 'policy']].apply(
    lambda d: tuple(d.sort_values('order_pos')['policy'])).unstack()
  distinct = orders.apply(lambda x: len(set(x)), axis=1)
  return dict(cv_median=float(cv.median()), cv_p95=float(cv.quantile(0.95)),
              rel_time_by_order_pos=[float(x) for x in pos.values],
              episodes_with_3_distinct_orders=int((distinct == 3).sum()), n_episodes=int(len(distinct)))


def e1_weights():
  m = pd.read_csv(E1_MANIFEST, keep_default_na=False)
  return (m[m['group'].isin(GROUPS)].groupby('family').size() / 64.0).to_dict()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--root', default='results/cplus/d8')
  ap.add_argument('--out', default=None)
  a = ap.parse_args()
  out = a.out or os.path.join(a.root, 'analysis')
  os.makedirs(out, exist_ok=True)
  R = dict(note='D-8 timing/memory. Balanced sample: 64 episodes per family; not the E1 distribution.')
  t, r = load_timing(a.root)
  w = t.pivot_table(index=['group', 'family', 'source_id', 'episode_key'], columns='policy', values='ms').reset_index()
  assert len(w) == 512 and w[[NUM, DEN]].notna().all().all()
  wts = e1_weights()
  w['w_bal'] = 1.0
  w['w_e1'] = w['family'].map(wts)
  R['H9b'] = {}
  for i, gname in enumerate(GROUPS):
    d = w[w['group'] == gname]
    R['H9b'][gname] = dict(
      balanced=boot_ratio(d, NUM, DEN, 'w_bal', SEED_H9B + i),
      e1_reweighted_descriptive=boot_ratio(d, NUM, DEN, 'w_e1', SEED_H9B + 10 + i),
      sum_ms={NUM: float(d[NUM].sum()), DEN: float(d[DEN].sum())}, n=int(len(d)))
  pols = sorted(t['policy'].unique())
  R['timing_by_policy'] = {}
  for i, gname in enumerate(GROUPS):
    d = w[w['group'] == gname]
    R['timing_by_policy'][gname] = {
      p: dict(sum_ms=float(d[p].sum()), median_ms=float(d[p].median()), p95_ms=float(d[p].quantile(0.95)),
              ratio_to_G_DSTAR=(None if p == 'G_DSTAR' else boot_ratio(d, p, 'G_DSTAR', 'w_bal', SEED_DESC + 100 * i + j, 2_000)))
      for j, p in enumerate(pols)}
  R['repetitions'] = rep_diagnostics(r)
  mp = os.path.join(a.root, 'memory', 'episodes.csv')
  if os.path.exists(mp):
    m = pd.read_csv(mp, keep_default_na=False)
    assert (m['built'] == 1).all() and m['episode_key'].nunique() == 512 and len(m) == 512 * N_POL
    m['mem_kib'] = m['mem_peak'] / 1024.0
    R['memory_tracemalloc_kib'] = {
      gname: {p: dict(median=float(x.median()), p95=float(x.quantile(0.95)), max=float(x.max()))
              for p, x in m[m['group'] == gname].groupby('policy')['mem_kib']}
      for gname in GROUPS}
    R['memory_limits'] = ('tracemalloc counts only allocations made through the Python allocators; it excludes '
                          'native buffers allocated outside them, interpreter and module baseline, objects created '
                          'before the run (map, predictor), RSS and OS-level memory. Peak is relative to the traced '
                          'level at the start of each policy run. Measured in a separate run (tracing slows code).')
  with open(os.path.join(out, 'd8_results.json'), 'w', encoding='utf-8') as f:
    json.dump(R, f, indent=1)
  w.to_csv(os.path.join(out, 'd8_timing_wide_ms.csv'), index=False)
  print(json.dumps(R['H9b'], indent=1))


if __name__ == '__main__':
  main()
