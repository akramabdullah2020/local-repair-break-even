"""Gate GE5 (closed-loop pilot on training) and exploratory E2 on v3 held-out closed loop (decision D-9).

GE5: no collisions; success >= 99 % for every policy; each MF run equals the AR_DSTAR or G_DSTAR run of the same
episode chosen by its table decision (edges, path length, success); policy order is a permutation per episode.
E2 (EXPLORATORY, v3 data already seen; must not be used to tune anything or change E1 hypotheses): the explicit MF
closed-loop runs on v3 seeds 3-7 against the existing v3 closed-loop AR/G rows (identity), and the closed-loop
ratio PRED_DSTAR / MF_OBS_DSTAR with a stratified cluster bootstrap (corrected origin clusters).
GE5b (supplementary, training only): the GE5 sample (index % 8 == 0) holds R in {3, 8} only, so the 8 MF_OBS keys
with R in {5, 12} -- including the two keys that choose repair (150|12, 200|12) -- were not exercised. GE5b runs the
same 15 policies on the same training seeds 0-2 with index % 8 == 4 (R in {5, 12}). No parameter, table or hypothesis
is changed. For each of the 16 MF_OBS keys the report gives the table decision, the episodes exercised, an independent
recomputation of the decision from choices_e2.json, and the identity with AR_DSTAR (repair) or G_DSTAR (replan).
Writes results/cplus/prep_ge5_e2.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import analyze_cplus as ac  # noqa: E402

EP = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']
MF = ['MF_OBS_DSTAR', 'MF_OBS_FAM_DSTAR', 'MF_CELL_DSTAR']


def identity(mf_rows, ref):
  """mf_rows: closed-loop rows of MF policies; ref: rows of AR_DSTAR and G_DSTAR (same episodes)."""
  r = ref.set_index(EP + ['policy'])
  out = {}
  for name in MF:
    m = mf_rows[mf_rows['policy'] == name]
    if not len(m):
      continue
    bad = 0
    for row in m.itertuples(index=False):
      d = row._asdict()
      key = tuple(d[k] for k in EP) + ('AR_DSTAR' if d['mf_attempt'] == 1 else 'G_DSTAR',)
      o = r.loc[key]
      if not (o['total_edges'] == d['total_edges'] and abs(o['path_len'] - d['path_len']) < 1e-9 and o['success'] == d['success']):
        bad += 1
    out[name] = dict(episodes=int(len(m)), mismatches=bad, share_repair=float(m['mf_attempt'].mean()))
  return out


def ge5(g):
  S = {}
  per = g.groupby('policy').agg(episodes=('success', 'size'), success=('success', 'mean'), collisions=('collision', 'sum'))
  orders = g.groupby(EP)['order_pos'].apply(lambda s: sorted(s.tolist()) == list(range(len(s))))
  S['GE5'] = dict(per_policy=per.reset_index().to_dict(orient='records'),
                  collisions=int(per['collisions'].sum()), min_success=float(per['success'].min()),
                  policy_order_is_permutation=bool(orders.all()),
                  mf_identity=identity(g[g['policy'].isin(MF)], g[g['policy'].isin(['AR_DSTAR', 'G_DSTAR'])]))
  S['GE5']['pass'] = bool(S['GE5']['collisions'] == 0 and S['GE5']['min_success'] >= 0.99 and orders.all()
                          and all(v['mismatches'] == 0 for v in S['GE5']['mf_identity'].values()))
  return S['GE5']


def obs_keys(g, ch):
  """Per-key coverage of MF_OBS_DSTAR over the 16 (size, R) keys, with an independent recomputation of the decision."""
  tab = ch['tables']['obs']
  m = g[g['policy'] == 'MF_OBS_DSTAR']
  r = g[g['policy'].isin(['AR_DSTAR', 'G_DSTAR'])].set_index(EP + ['policy'])
  rows = []
  for k in sorted(tab, key=lambda x: tuple(map(int, x.split('|')))):
    size, R = map(int, k.split('|'))
    sub = m[(m['size'] == size) & (m['R'] == R)]
    want = bool(tab[k]); ref = 'AR_DSTAR' if want else 'G_DSTAR'
    dec_bad = int((sub['mf_attempt'].astype(bool) != want).sum())
    bad = 0
    for row in sub.itertuples(index=False):
      d = row._asdict(); o = r.loc[tuple(d[c] for c in EP) + (ref,)]
      if not (o['total_edges'] == d['total_edges'] and abs(o['path_len'] - d['path_len']) < 1e-9
              and o['success'] == d['success']):
        bad += 1
    rows.append(dict(key=k, table_decision='repair' if want else 'replan', compared_with=ref, episodes=int(len(sub)),
                     decision_mismatches=dec_bad, run_mismatches=bad))
  return dict(keys=rows, keys_exercised=sum(x['episodes'] > 0 for x in rows), keys_total=len(rows),
              repair_keys=[x['key'] for x in rows if x['table_decision'] == 'repair'],
              repair_episodes=sum(x['episodes'] for x in rows if x['table_decision'] == 'repair'),
              pass_=bool(all(x['episodes'] > 0 and x['decision_mismatches'] == 0 and x['run_mismatches'] == 0
                             for x in rows)))


def load(name):
  g = pd.read_csv(os.path.join(BASE, 'results', 'cplus', name, 'episodes.csv'))
  return g[g['built'] == 1]


def main():
  S = {}
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  g5, g5b = load('prep_ge5'), load('prep_ge5b')
  S['GE5'] = ge5(g5)
  S['GE5b_supplementary_R5_R12'] = ge5(g5b)
  S['MF_OBS_key_coverage_GE5_plus_GE5b'] = obs_keys(pd.concat([g5, g5b]), ch)
  S['GE5_overall_pass'] = bool(S['GE5']['pass'] and S['GE5b_supplementary_R5_R12']['pass']
                               and S['MF_OBS_key_coverage_GE5_plus_GE5b']['pass_'])
  # E2 exploratory on v3
  e = pd.read_csv(os.path.join(BASE, 'results', 'cplus', 'e2_exploratory_v3', 'episodes.csv'))
  v = pd.read_csv(os.path.join(BASE, 'results', 'v3_closed_loop', 'episodes.csv'))
  e = e[e['built'] == 1]; v = v[v['built'] == 1]
  ident = identity(e, v[v['policy'].isin(['AR_DSTAR', 'G_DSTAR'])])
  w = pd.concat([v[v['policy'] == 'PRED_DSTAR'], e[e['policy'] == 'MF_OBS_DSTAR']])
  w = w.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first').dropna().reset_index()
  nm = v.groupby(EP)['map_name'].first().reset_index()
  b = len(w); w = w.merge(nm, on=EP, how='inner'); assert len(w) == b
  w['family'] = w['map_type']; w['cluster'] = ac.origin(w)
  cs = ac.cluster_sums(w, ['PRED_DSTAR', 'MF_OBS_DSTAR'])
  r, d = ac.boot(cs, 'PRED_DSTAR', 'MF_OBS_DSTAR', 2000, 2026121960)
  S['E2_exploratory_v3'] = dict(
    status='EXPLORATORY (D-9): v3 held-out data already seen; not used to tune anything or to change E1 hypotheses',
    mf_identity_vs_v3_AR_G=ident, closed_loop_PRED_over_MF_OBS=dict(ratio=r, ci95=ac.ci(d), n_clusters=int(len(cs)),
                                                                     n_episodes=int(len(w))),
    success=e.groupby('policy')['success'].mean().to_dict(), collisions=int(e['collision'].sum()))
  with open(os.path.join(BASE, 'results', 'cplus', 'prep_ge5_e2.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=float)
  print(json.dumps(S, indent=1, default=float)[:4000])


if __name__ == '__main__':
  main()
