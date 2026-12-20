"""D8-Audit (read-only): re-checks the D-8 results and decomposes time, from the existing files only.
No experiment is run. Writes results/cplus/d8_audit/audit.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
D = 'results/cplus/d8'
OUT = 'results/cplus/d8_audit'
GROUPS = ['G', 'P', 'N']
OPS = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K_DSTAR',
       'A_DSTAR', 'MF_OBS_DSTAR']
EPK = ['group', 'family', 'source_id', 'map_type', 'map_name', 'size', 'density', 'seed', 'R', 'blockage',
       'episode_key', 'policy']
R = {}


def rd(x, k=4):
  return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


# ------------------------------------------------------------------ load raw data (independent of the analysis)
s = pd.read_csv(f'{D}/timing_single/episodes.csv', keep_default_na=False)
r = pd.read_csv(f'{D}/timing_reps/episodes.csv', keep_default_na=False)
m = pd.read_csv(f'{D}/memory/episodes.csv', keep_default_na=False)
es = pd.read_csv(f'{D}/timing_single/events.csv', keep_default_na=False)
er = pd.read_csv(f'{D}/timing_reps/events.csv', keep_default_na=False)
res = json.load(open(f'{D}/analysis/d8_results.json', encoding='utf-8'))
NUMS = ['wall_s', 'total_ms', 'total_edges', 'path_len', 'steps', 'n_events', 'success', 'collision']

# 2. repetitions: 3 per (episode, policy), aggregated by median, never pooled as episodes
cnt = r.groupby(['episode_key', 'policy']).size()
same_work = r.groupby(['episode_key', 'policy'])[['total_edges', 'path_len', 'steps']].nunique().max()
rm = r.groupby(EPK, as_index=False)[NUMS].median()
t = pd.concat([s[EPK + NUMS], rm], ignore_index=True)
t['ms'] = 1000 * t['wall_s']
R['repetitions'] = dict(
  reps_per_episode_policy=sorted(set(cnt.tolist())), n_episode_policy=int(len(cnt)),
  work_identical_across_reps=bool((same_work == 1).all()),
  rows_after_aggregation=int(len(t)), episodes_after_aggregation=int(t['episode_key'].nunique()),
  analysis_wide_rows=int(len(pd.read_csv(f'{D}/analysis/d8_timing_wide_ms.csv'))),
  orders_distinct=int(r.groupby(['episode_key', 'rep']).apply(
    lambda d: tuple(d.sort_values('order_pos')['policy']), include_groups=False).unstack().nunique(axis=1).eq(3).sum()))


# 3. bootstrap: independent implementation (loop over families, clusters resampled with replacement)
def boot_indep(df, num, den, seed, B=10_000, w=None):
  df = df.copy(); df['_w'] = 1.0 if w is None else df['family'].map(w)
  cs = df.groupby(['family', 'source_id']).apply(
    lambda g: pd.Series(dict(n=(g[num] * g['_w']).sum(), d=(g[den] * g['_w']).sum())), include_groups=False)
  cs = cs.reset_index()
  rng = np.random.default_rng(seed); A = np.zeros(B); Dn = np.zeros(B)
  for _, g in cs.groupby('family'):
    a, d = g['n'].to_numpy(), g['d'].to_numpy(); idx = rng.integers(0, len(a), size=(B, len(a)))
    A += a[idx].sum(1); Dn += d[idx].sum(1)
  dr = A / Dn
  return float(cs['n'].sum() / cs['d'].sum()), [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))], int(len(cs))


w = t.pivot_table(index=['group', 'family', 'source_id', 'map_type', 'map_name', 'episode_key'], columns='policy',
                  values='ms').reset_index()
e1 = pd.read_csv('results/cplus/e1_manifest_episodes.csv', keep_default_na=False)
wts = (e1[e1['group'].isin(GROUPS)].groupby('family').size() / 64.0).to_dict()
chk = {}
for i, g in enumerate(GROUPS):
  d = w[w['group'] == g]
  p, ci, nc = boot_indep(d, 'PRED_DSTAR', 'MF_OBS_DSTAR', 2026122001 + i)
  pw, ciw, _ = boot_indep(d, 'PRED_DSTAR', 'MF_OBS_DSTAR', 2026122011 + i, w=wts)
  ref = res['H9b'][g]
  chk[g] = dict(point=rd(p, 6), ci=[rd(c, 6) for c in ci], clusters=nc,
                match_balanced=bool(abs(p - ref['balanced']['point']) < 1e-9 and
                                    np.allclose(ci, ref['balanced']['ci95'], atol=1e-9)),
                match_e1w=bool(abs(pw - ref['e1_reweighted_descriptive']['point']) < 1e-9 and
                               np.allclose(ciw, ref['e1_reweighted_descriptive']['ci95'], atol=1e-9)))
# cluster definition: source_id vs the E1 origin (generated: map_type|size|density|seed; Moving AI: map file)
gen = w['map_type'].isin(['random', 'rooms'])
w['origin'] = np.where(gen, w['source_id'], w['map_type'] + '/' + w['map_name'].astype(str))
chk['cluster_is_source_map'] = bool((w.groupby('source_id')['origin'].nunique() == 1).all() and
                                    (w.groupby('origin')['source_id'].nunique() == 1).all())
chk['pairing'] = 'num and den summed inside the same cluster draw; every episode has all 15 policies: ' + \
                 str(bool(t.groupby('episode_key')['policy'].nunique().eq(15).all()))
R['bootstrap_check'] = chk

# 4. weights and distributions
e1c = e1[e1['group'].isin(GROUPS)]
cell_bal = e1c.groupby(['family', 'size', 'R', 'blockage']).size().groupby('family').nunique().eq(1).all()
d8 = pd.read_csv(f'{D}/d8_sample.csv', keep_default_na=False)
R['weights'] = dict(
  e1_family_weight=wts, e1_cells_balanced_within_family=bool(cell_bal),
  e1_group_share={g: rd(len(e1[e1.group == g]) / len(e1), 4) for g in ['G', 'P', 'N', 'S']},
  d8_group_share={g: rd((d8.group == g).mean(), 4) for g in GROUPS},
  e1_family_share_within_group={g: (e1c[e1c.group == g].family.value_counts(normalize=True).round(4).to_dict()) for g in GROUPS},
  d8_family_share_within_group={g: (d8[d8.group == g].family.value_counts(normalize=True).round(4).to_dict()) for g in GROUPS},
  e1_G_density=e1c[e1c.group == 'G'].density.value_counts(normalize=True).round(3).to_dict(),
  d8_G_density=d8[d8.group == 'G'].density.astype(float).value_counts(normalize=True).round(3).to_dict(),
  S_in_d8=int((d8.group == 'S').sum()))

# ------------------------------------------------------------------ 5-8 time decomposition
evs = pd.concat([es.assign(rep=0), er], ignore_index=True)
evm = evs.groupby(['group', 'family', 'source_id', 'episode_key', 'policy', 'event_idx', 'action'],
                  as_index=False)[['ms', 'edges']].median()
ev_sum = evm.groupby(['episode_key', 'policy'])['ms'].sum().rename('event_ms')
t = t.merge(ev_sum, on=['episode_key', 'policy'], how='left').fillna({'event_ms': 0.0})
t['outside_ms'] = t['ms'] - t['total_ms']
t['nonblock_ms'] = t['total_ms'] - t['event_ms']
dec = {}
for g in GROUPS:
  dg = t[t.group == g]
  S = dg.groupby('policy')[['ms', 'total_ms', 'event_ms', 'nonblock_ms', 'outside_ms', 'total_edges', 'steps']].sum()
  med_share = dg.assign(sh=dg.total_ms / dg.ms).groupby('policy')['sh'].median()
  dec[g] = {p: dict(wall_s=rd(S.loc[p, 'ms'] / 1000, 2), total_ms_s=rd(S.loc[p, 'total_ms'] / 1000, 3),
                    blocking_event_ms_s=rd(S.loc[p, 'event_ms'] / 1000, 3),
                    nonblocking_update_ms_s=rd(S.loc[p, 'nonblock_ms'] / 1000, 3),
                    outside_s=rd(S.loc[p, 'outside_ms'] / 1000, 2),
                    share_sum=rd(S.loc[p, 'total_ms'] / S.loc[p, 'ms'], 4), share_median=rd(med_share[p], 4),
                    outside_us_per_step=rd(1000 * S.loc[p, 'outside_ms'] / S.loc[p, 'steps'], 1),
                    total_ms_per_kedge=rd(1000 * S.loc[p, 'total_ms'] / max(S.loc[p, 'total_edges'], 1), 4),
                    edges=int(S.loc[p, 'total_edges']), steps=int(S.loc[p, 'steps']))
            for p in OPS + ['OCU_DSTAR']}
  for a, b in [('K_DSTAR', 'G_DSTAR'), ('G_ASTAR', 'G_DSTAR'), ('ARU_DSTAR', 'K_DSTAR'), ('PRED_DSTAR', 'MF_OBS_DSTAR')]:
    dw = S.loc[a, 'ms'] - S.loc[b, 'ms']; dt = S.loc[a, 'total_ms'] - S.loc[b, 'total_ms']
    dec[g][f'{a}-{b}'] = dict(d_wall_s=rd(dw / 1000, 3), d_total_ms_s=rd(dt / 1000, 3), d_outside_s=rd((dw - dt) / 1000, 3),
                              wall_ratio=rd(S.loc[a, 'ms'] / S.loc[b, 'ms'], 4),
                              share_of_d_wall_from_events=rd(dt / dw if dw else np.nan, 3),
                              d_steps=int(S.loc[a, 'steps'] - S.loc[b, 'steps']))
R['decomposition'] = dec

# 8. predictor overhead: first blocking event, identical state for all D* Lite policies; pairs with the same action and
#    the same edge count differ only by the predictor call (features + model) plus timing noise.
first = evm[evm.event_idx == 0].set_index(['episode_key', 'policy'])


def paired_first(a, b):
  x = first.xs(a, level='policy'); y = first.xs(b, level='policy')
  j = x.join(y, lsuffix='_a', rsuffix='_b', how='inner')
  j = j[(j.action_a == j.action_b) & (j.edges_a == j.edges_b)]
  dlt = j.ms_a - j.ms_b
  return dict(n=int(len(j)), median_diff_ms=rd(dlt.median(), 3), mean_diff_ms=rd(dlt.mean(), 3),
              p25=rd(dlt.quantile(.25), 3), p75=rd(dlt.quantile(.75), 3),
              median_ms_b=rd(j.ms_b.median(), 3), median_ratio=rd((j.ms_a / j.ms_b).median(), 3),
              by_action=j.groupby('action_a').size().to_dict())


R['predictor_first_event'] = {
  'PRED_vs_MF_OBS': paired_first('PRED_DSTAR', 'MF_OBS_DSTAR'),
  'PRED_vs_G_DSTAR': paired_first('PRED_DSTAR', 'G_DSTAR'),
  'PREDTAU_vs_G_DSTAR': paired_first('PREDTAU_DSTAR', 'G_DSTAR'),
  'control_MF_OBS_vs_G_DSTAR': paired_first('MF_OBS_DSTAR', 'G_DSTAR'),
  'control_ARU_vs_K16': paired_first('ARU_DSTAR', 'K_DSTAR'),
  'control_PRED_vs_PREDTAU': paired_first('PRED_DSTAR', 'PREDTAU_DSTAR'),
}
# per group
R['predictor_first_event_by_group'] = {}
for g in GROUPS:
  keys = set(t[t.group == g].episode_key)
  sub = first[first.index.get_level_values(0).isin(keys)]
  fx = first; first = sub
  R['predictor_first_event_by_group'][g] = dict(PRED_vs_G_DSTAR=paired_first('PRED_DSTAR', 'G_DSTAR'),
                                                control_MF_OBS_vs_G_DSTAR=paired_first('MF_OBS_DSTAR', 'G_DSTAR'))
  first = fx
# timing resolution: identical work, different policy labels (ARU vs K16 where edges, path, steps are equal)
pv = t.pivot_table(index=['group', 'episode_key'], columns='policy', values=['total_edges', 'total_ms', 'ms', 'steps'])
same = (pv['total_edges']['ARU_DSTAR'] == pv['total_edges']['K_DSTAR']) & (pv['steps']['ARU_DSTAR'] == pv['steps']['K_DSTAR'])
R['identical_work_ARU_K16'] = {g: dict(
  n_identical=int(same.xs(g).sum()), n=int(len(same.xs(g))),
  total_ms_ratio=rd(pv['total_ms']['ARU_DSTAR'].xs(g)[same.xs(g)].sum() / pv['total_ms']['K_DSTAR'].xs(g)[same.xs(g)].sum(), 4),
  wall_ratio=rd(pv['ms']['ARU_DSTAR'].xs(g)[same.xs(g)].sum() / pv['ms']['K_DSTAR'].xs(g)[same.xs(g)].sum(), 4),
  per_episode_abs_log_ratio_median=rd(np.median(np.abs(np.log(pv['ms']['ARU_DSTAR'].xs(g)[same.xs(g)] /
                                                             pv['ms']['K_DSTAR'].xs(g)[same.xs(g)]))), 4))
  for g in GROUPS}

# ------------------------------------------------------------------ 9-12 unified table, tau-b, tails, memory
mm = m[m.policy.isin(OPS)]
uni = {}
for g in GROUPS:
  dg = t[(t.group == g) & t.policy.isin(OPS)]
  S = dg.groupby('policy')[['total_edges', 'total_ms', 'ms', 'path_len']].sum()
  base = S.loc['G_DSTAR']
  mg = mm[mm.group == g].groupby('policy')['mem_peak']
  uni[g] = {p: dict(edges_ratio=rd(S.loc[p, 'total_edges'] / base.total_edges), total_ms_ratio=rd(S.loc[p, 'total_ms'] / base.total_ms),
                    wall_ratio=rd(S.loc[p, 'ms'] / base.ms), path_ratio=rd(S.loc[p, 'path_len'] / base.path_len),
                    edges_sum=int(S.loc[p, 'total_edges']), total_ms_sum_s=rd(S.loc[p, 'total_ms'] / 1000, 3),
                    wall_sum_s=rd(S.loc[p, 'ms'] / 1000, 2),
                    mem_peak_median_kib=rd(mg.median()[p] / 1024, 0), mem_peak_max_kib=rd(mg.max()[p] / 1024, 0),
                    success=rd(dg[dg.policy == p].success.mean(), 4), collisions=int(dg[dg.policy == p].collision.sum()),
                    success_memory_run=rd(mm[(mm.group == g) & (mm.policy == p)].success.mean(), 4))
            for p in OPS}
  e_r = [S.loc[p, 'total_edges'] for p in OPS]; m_r = [S.loc[p, 'total_ms'] for p in OPS]; w_r = [S.loc[p, 'ms'] for p in OPS]
  # cluster bootstrap of tau-b (exploratory)
  rng = np.random.default_rng(2026122099)
  cs = dg.groupby(['family', 'source_id', 'policy'])[['total_edges', 'total_ms', 'ms']].sum().unstack('policy')
  taus = {'edges_vs_eventms': [], 'edges_vs_wall': [], 'eventms_vs_wall': []}
  fams = cs.index.get_level_values('family')
  for _ in range(1000):
    idx = np.concatenate([rng.choice(np.where(fams == f)[0], size=(fams == f).sum()) for f in np.unique(fams)])
    b = cs.iloc[idx].sum()
    E_, M_, W_ = [b['total_edges'][OPS].values, b['total_ms'][OPS].values, b['ms'][OPS].values]
    taus['edges_vs_eventms'].append(kendalltau(E_, M_).statistic); taus['edges_vs_wall'].append(kendalltau(E_, W_).statistic)
    taus['eventms_vs_wall'].append(kendalltau(M_, W_).statistic)
  uni[g]['kendall_tau_b'] = dict(
    edges_vs_eventms=rd(kendalltau(e_r, m_r).statistic, 3), edges_vs_wall=rd(kendalltau(e_r, w_r).statistic, 3),
    eventms_vs_wall=rd(kendalltau(m_r, w_r).statistic, 3),
    ci95={k: [rd(np.percentile(v, 2.5), 3), rd(np.percentile(v, 97.5), 3)] for k, v in taus.items()},
    without_G_ASTAR=dict(edges_vs_eventms=rd(kendalltau(e_r[1:], m_r[1:]).statistic, 3),
                         edges_vs_wall=rd(kendalltau(e_r[1:], w_r[1:]).statistic, 3)))
R['unified'] = uni

tails = {}
for g in GROUPS:
  tails[g] = {}
  for p in ['ARU_DSTAR', 'K_DSTAR', 'G_DSTAR', 'G_ASTAR']:
    dg = t[(t.group == g) & (t.policy == p)]
    ev = evm[(evm.group == g) & (evm.policy == p)]
    q = lambda x: dict(median=rd(x.median(), 3), p95=rd(x.quantile(.95), 3), p99=rd(x.quantile(.99), 3), max=rd(x.max(), 3))  # noqa: E731
    tails[g][p] = dict(n_episodes=int(len(dg)), episode_wall_ms=q(dg.ms), episode_total_ms=q(dg.total_ms),
                       episode_edges=q(dg.total_edges), n_events=int(len(ev)), event_ms=q(ev.ms), event_edges=q(ev.edges))
R['tails'] = tails
R['memory_check'] = dict(
  mem_peak_ge_mem_end=bool((m.mem_peak >= m.mem_end).all()),
  note='mem_peak = tracemalloc peak since reset_peak() minus traced size at policy start (run_closed_loop.run_one); '
       'tracemalloc started in the worker initializer after the predictor was loaded; scenario built before the baseline.')
os.makedirs(OUT, exist_ok=True)
json.dump(R, open(f'{OUT}/audit.json', 'w', encoding='utf-8'), indent=1, default=str)
print(json.dumps(dict(rep=R['repetitions'], boot=R['bootstrap_check']), indent=1, default=str))
