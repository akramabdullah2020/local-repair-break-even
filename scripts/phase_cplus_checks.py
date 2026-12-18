"""Phase C+ verification checks on EXISTING v3 data (post-hoc analysis; no experiment is run).

Reads only frozen v3 outputs and writes to results/v3_cplus_checks/. Nothing in results/v3_* is modified.

  C31  oracle gaps with both denominators (saving vs always-repair, and excess of always-repair over the oracle),
       episode- and source-map-clustered bootstrap CIs
  C32  model-free cell rule (train winner per cell): numerical proof that the cell-mean aggregation equals the
       sum of the executed paired-protocol episode costs; coverage / join losses; comparison with the learned
       predictors on the same episodes (event-level paired protocol only: NOT closed-loop, NOT wall-clock)
  C33  kappa by split (train / held-out), pooled vs per-cell median, NaN cells, and the source of the "0.13%"
  C34  E4 audit: ARU vs ORACLE_U code-path equivalence (actions, edges), paired per-event ms, run-order effect,
       NaN / zero-event handling of the rank correlations
  E8   exploratory value of future information: (OCU - EOU) / ARU on the covered episodes, clustered CI,
       share of the episode-oracle saving captured by the myopic oracle, breakdowns, coverage sensitivity

All v3 analyses here are EXPLORATORY (the data were already seen). Run:  python scripts/phase_cplus_checks.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, 'scripts'))
from src.policies import generalized_break_even_table, break_even_components  # noqa: E402
from analyze_v3 import v3_policy_costs, episode_table, EP, CELL  # noqa: E402
from review_analyses import boot_ratio, source_cluster  # noqa: E402

R = lambda *p: os.path.join(BASE, *p)  # noqa: E731
OUT = R('results', 'v3_cplus_checks'); T = os.path.join(OUT, 'tables')
N_BOOT = 2000


def j(o):
  if isinstance(o, dict):
    return {str(k): j(v) for k, v in o.items()}
  if isinstance(o, (list, tuple)):
    return [j(v) for v in o]
  if isinstance(o, (np.floating, float)):
    return None if not np.isfinite(o) else float(o)
  if isinstance(o, (np.integer,)):
    return int(o)
  if isinstance(o, np.bool_):
    return bool(o)
  return o


def ids(ep):
  eid = ep[EP].astype(str).agg('|'.join, axis=1)
  sid = source_cluster(ep)
  return eid, sid


def both_ci(num, den, eid, sid):
  e = boot_ratio(num, den, eid, seed=0); s = boot_ratio(num, den, sid, seed=1)
  return dict(ratio=e['ratio'], ci_episode=[e['ci_low'], e['ci_high']], ci_source_map=[s['ci_low'], s['ci_high']],
              n_episode_clusters=e['n_clusters'], n_source_clusters=s['n_clusters'])


def gaps(num, den, eid, sid):
  """oracle (num) vs always-repair (den): saving = 1 - num/den ; excess = den/num - 1."""
  a = both_ci(num, den, eid, sid); b = both_ci(den, num, eid, sid)
  return dict(
    sum_oracle=float(num.sum()), sum_always_repair=float(den.sum()),
    saving_1_minus_oracle_over_repair=dict(value=1 - a['ratio'], ci_episode=[1 - a['ci_episode'][1], 1 - a['ci_episode'][0]],
                                            ci_source_map=[1 - a['ci_source_map'][1], 1 - a['ci_source_map'][0]]),
    excess_repair_over_oracle_minus_1=dict(value=b['ratio'] - 1, ci_episode=[b['ci_episode'][0] - 1, b['ci_episode'][1] - 1],
                                           ci_source_map=[b['ci_source_map'][0] - 1, b['ci_source_map'][1] - 1]),
    n_episode_clusters=a['n_episode_clusters'], n_source_clusters=a['n_source_clusters'])


# ------------------------------------------------------------------------------------------ C31
def c31(ep, eps, S):
  eid, sid = ids(ep)
  out = {'H1_myopic_all_episodes_with_events': gaps(ep['OCU_DSTAR'], ep['ARU_DSTAR'], eid, sid)}
  E = eps.merge(ep[EP + ['ARU_DSTAR', 'G_DSTAR', 'OCU_DSTAR', 'map_name']], on=EP, how='inner', suffixes=('_x', ''))
  E = E[E['n_events'] > 0]; cov = E[E['EOU_covered'] == 1]
  ce, cs = ids(cov)
  out['H2_episode_oracle_covered'] = gaps(cov['EOU_total_edges'], cov['ARU_DSTAR'], ce, cs)
  out['H1_myopic_on_covered'] = gaps(cov['OCU_DSTAR'], cov['ARU_DSTAR'], ce, cs)
  out['coverage'] = dict(episodes_with_events=int(len(E)), covered=int(len(cov)), share=float(len(cov) / len(E)))
  out['method'] = ('ratio of episode sums; nonparametric cluster bootstrap, 2000 resamples, percentile 95% CI; '
                   'clusters = episode, or source map (Moving AI crops share their source map; generated maps are '
                   'one cluster per episode). Seeds 0 (episode) and 1 (source map), as in the B-Audit.')
  S['C31_oracle_gaps'] = out
  return cov


# ------------------------------------------------------------------------------------------ C32
def mf_rule(tr, ev, ep, rep, S_key, S, keys=CELL, name=None):
  """train winner per cell between repair-first (rep) + D* Lite and D* Lite at every event."""
  pol = {'B': 'AR_DSTAR', 'U': 'ARU_DSTAR'}[rep]
  Tt = generalized_break_even_table(tr, keys, rep, 'dstar')
  Ee = generalized_break_even_table(ev, keys, rep, 'dstar')
  T5 = Tt[Tt['n'] >= 5]
  # decision per cell from training only; cells missing / too small in training -> default D* Lite
  dec = T5['pays_true']
  cells_ev = Ee.index
  miss = cells_ev.difference(T5.index)
  d_all = pd.Series(False, index=cells_ev); d_all.loc[dec.index.intersection(cells_ev)] = dec.loc[dec.index.intersection(cells_ev)]
  # (1) aggregation identity: sum_cells n_ev * (RF_ev or C_GD_ev)
  agg = float(np.where(d_all, Ee['RF'], Ee['C_GD']) @ Ee['n'])
  # (2) executed paired-protocol cost: per episode take AR/ARU_DSTAR or G_DSTAR (cell is constant within an episode)
  key = ep[keys].apply(tuple, axis=1)
  rep_ep = key.map(lambda k: bool(d_all.get(k, False))).values
  mf = np.where(rep_ep, ep[pol], ep['G_DSTAR'])
  ep[name or f'MF{rep}_DSTAR'] = mf
  # cells are a subset of the episode key: verify that no episode spans two cells
  span = int(ep.groupby(EP)[keys].nunique().max().max())
  res = dict(policy_pair=f'{pol} vs G_DSTAR', cell_keys=list(keys), train_cells=int(len(Tt)), train_cells_n_ge_5=int(len(T5)),
             eval_cells=int(len(Ee)), eval_cells_missing_in_train_or_n_lt_5=int(len(miss)),
             eval_events_in_missing_cells=int(Ee.loc[miss, 'n'].sum()) if len(miss) else 0,
             cells_choose_repair=int(d_all.sum()),
             aggregation_cost=agg, executed_episode_sum=float(mf.sum()),
             abs_difference=float(abs(agg - mf.sum())), max_cells_per_episode=span,
             note=('identity: cell mean x n_ev equals the sum of per-event paired costs, which sum to the '
                   'episode cost of the policy actually followed in that episode (one decision per episode '
                   'because the cell is part of the episode key). Exact for the paired event-level protocol; '
                   'it says nothing about closed-loop cost or wall-clock time.'))
  S[S_key] = res


def c32(tr, ev, ep, S):
  out = {}
  mf_rule(tr, ev, ep, 'B', 'tmp', out); out['MF_B'] = out.pop('tmp')
  mf_rule(tr, ev, ep, 'U', 'tmp', out); out['MF_U'] = out.pop('tmp')
  # observable-only variant: the blockage type is a scenario label the robot does not observe when it decides
  mf_rule(tr, ev, ep, 'B', 'tmp', out, keys=['map_type', 'size', 'R'], name='MFBOBS_DSTAR')
  out['MF_B_observable_keys'] = out.pop('tmp')
  eid, sid = ids(ep)
  pols = ['G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K16_DSTAR', 'A_DSTAR',
          'MFB_DSTAR', 'MFBOBS_DSTAR', 'MFU_DSTAR', 'ORACLE_DSTAR', 'OCU_DSTAR']
  out['ratio_vs_G_DSTAR'] = {p: both_ci(ep[p], ep['G_DSTAR'], eid, sid) for p in pols if p in ep}
  rows = []
  for a in ['MFB_DSTAR', 'MFBOBS_DSTAR', 'MFU_DSTAR']:
    for b in ['PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'G_DSTAR']:
      d = ep[a] - ep[b]
      nz = d[d != 0]
      p = float(stats.wilcoxon(ep[a], ep[b]).pvalue) if len(nz) else 1.0
      r = both_ci(ep[a], ep[b], eid, sid)
      rows.append(dict(policy=a, versus=b, ratio=r['ratio'], ci_source_map=r['ci_source_map'],
                       share_cheaper=float((d < 0).mean()), share_equal=float((d == 0).mean()),
                       share_costlier=float((d > 0).mean()), p_wilcoxon=p))
  tt = pd.DataFrame(rows)
  m = len(tt); order = np.argsort(tt['p_wilcoxon'].values); adj = np.empty(m); run = 0
  for i, k in enumerate(order):
    run = max(run, min(1.0, (m - i) * tt['p_wilcoxon'].values[k])); adj[k] = run
  tt['p_holm_within_this_table'] = adj
  tt.to_csv(os.path.join(T, 'c32_model_free_vs_predictors.csv'), index=False)
  out['paired_tests'] = tt.to_dict(orient='records')
  out['status'] = ('exploratory, post-hoc on held-out v3; event-level paired cost only. Closed-loop cost, '
                   'wall-clock time, path length and success of the model-free rule are NOT measured (E2).')
  S['C32_model_free'] = out


# ------------------------------------------------------------------------------------------ C33
def c33(tr, ev, S):
  out = {}
  for rep in ['B', 'U']:
    for fb in ['dstar', 'astar']:
      k = f'{rep}_{fb}'; r = {}
      for nm, df in [('train', tr), ('eval', ev)]:
        t = generalized_break_even_table(df, CELL, rep, fb); t5 = t[t['n'] >= 5]
        c = break_even_components(df, rep, fb); Rr = df['R']
        pooled = {}
        for rv in sorted(df['R'].unique()):
          m = Rr == rv; F = c.loc[m, 'F'] == 1
          pooled[int(rv)] = float(c.loc[m, 'after'].sum() / F.sum() / c.loc[m, 'direct'].mean()) if F.sum() else None
        r[nm] = dict(
          cells_n_ge_5=int(len(t5)), cells_kappa_nan=int(t5['kappa'].isna().sum()),
          per_cell_median_by_R={int(a): float(b) for a, b in t5['kappa'].groupby(level='R').median().items()},
          per_cell_nonnan_by_R={int(a): int(b) for a, b in t5['kappa'].groupby(level='R').count().items()},
          pooled_by_R=pooled,
          pooled_all=float(c['after'].sum() / c['F'].sum() / c['direct'].mean()))
      out[k] = r
  out['source_of_0p13_percent'] = (
    'max over the 4 combinations of |eval_cost_tewari_minus_generalized_rel_fallback| (E7, Phase C-Audit) = '
    'U + A* (+0.129%). It is a MEASURED event-level paired cost (sum over held-out events of the per-event '
    'costs of the policy chosen per cell, which is exact by the C32 identity) on the cells with n >= 5 in both '
    'splits, divided by the cost of calling the fallback at every event on the same cells. It is not '
    'closed-loop, not wall-clock, and not a share of total navigation cost.')
  S['C33_kappa'] = out


# ------------------------------------------------------------------------------------------ C34
def c34(S):
  d = R('results', 'v3_resources', 'timing_d3')
  ep = pd.read_csv(os.path.join(d, 'episodes.csv')); evs = pd.read_csv(os.path.join(d, 'events.csv'))
  K = ['map_type', 'size', 'density', 'R', 'blockage', 'seed', 'cfg_index']
  out = {}
  a = ep[ep.policy == 'ARU_DSTAR'].set_index(K); o = ep[ep.policy == 'ORACLE_U_DSTAR'].set_index(K)
  a, o = a.align(o, join='inner', axis=0)
  out['episodes_paired'] = int(len(a))
  out['identical_edges'] = int((a['total_edges'] == o['total_edges']).sum())
  out['identical_path_len'] = int((np.isclose(a['path_len'], o['path_len'])).sum())
  out['identical_n_events'] = int((a['n_events'] == o['n_events']).sum())
  out['identical_n_repair_ok'] = int((a['n_repair_ok'] == o['n_repair_ok']).sum())
  ea = evs[evs.policy == 'ARU_DSTAR'].set_index(K + ['event_idx']); eo = evs[evs.policy == 'ORACLE_U_DSTAR'].set_index(K + ['event_idx'])
  ea, eo = ea.align(eo, join='inner', axis=0)
  out['events_paired'] = int(len(ea))
  out['identical_event_actions'] = int((ea['action'] == eo['action']).sum())
  out['identical_event_edges'] = int((ea['edges'] == eo['edges']).sum())
  out['actions_ARU'] = ea['action'].value_counts().to_dict()
  # per-event timing difference
  dm = eo['ms'] - ea['ms']; lr = np.log(eo['ms'] / ea['ms'])
  out['event_ms'] = dict(median_ARU=float(ea['ms'].median()), median_ORACLE_U=float(eo['ms'].median()),
                         median_log_ratio=float(lr.median()), share_oracle_slower=float((dm > 0).mean()),
                         p_wilcoxon=float(stats.wilcoxon(eo['ms'], ea['ms']).pvalue),
                         p_sign=float(stats.binomtest(int((dm > 0).sum()), int((dm != 0).sum())).pvalue),
                         sum_ratio=float(eo['ms'].sum() / ea['ms'].sum()))
  lre = np.log(o['total_ms'] / a['total_ms']).replace([np.inf, -np.inf], np.nan)
  out['episode_ms'] = dict(n_nonzero=int(lre.notna().sum()), median_log_ratio=float(lre.median()),
                           p_wilcoxon=float(stats.wilcoxon(o['total_ms'], a['total_ms']).pvalue),
                           sum_ratio=float(o['total_ms'].sum() / a['total_ms'].sum()))
  # run order is fixed in run_closed_loop.run_one: the 12 policies run back to back in POLICIES order
  order = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'PRED_DSTAR',
           'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K_DSTAR', 'A_DSTAR', 'OCU_DSTAR']
  out['run_order'] = dict(fixed_order=order, ARU_position=4, ORACLE_U_position=6, randomized=False)
  # ms per 1000 edges by position for policies with identical work: AR vs ORACLE (bounded) is not identical,
  # so the only identical-work pair is ARU / ORACLE_U; report it as the noise floor of single-run timing
  out['noise_floor_abs_rel_diff'] = dict(
    median=float((2 * (o['total_ms'] - a['total_ms']).abs() / (o['total_ms'] + a['total_ms'])).median()),
    p95=float((2 * (o['total_ms'] - a['total_ms']).abs() / (o['total_ms'] + a['total_ms'])).quantile(0.95)))
  # NaN / zero-event handling in the E4 rank correlations
  w = ep.pivot_table(index=K, columns='policy', values='total_edges')
  zero = (w.fillna(0) == 0).all(axis=1)
  impl = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K_DSTAR', 'A_DSTAR']
  wm = ep.pivot_table(index=K, columns='policy', values='total_ms')
  taus = []
  for idx in w.index:
    x = w.loc[idx, impl].values; y = wm.loc[idx, impl].values
    taus.append(stats.kendalltau(x, y).statistic if np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan)
  taus = pd.Series(taus, index=w.index)
  ev0 = ep.groupby(K)['n_events'].max() == 0
  out['rank_correlation_denominators'] = dict(
    episodes=int(len(w)), episodes_all_edges_zero=int(zero.sum()), episodes_without_events=int(ev0.sum()),
    tau_nan=int(taus.isna().sum()), tau_median_nan_dropped=float(taus.median()),
    share_tau_ge_0p8_over_defined=float((taus >= 0.8).sum() / taus.notna().sum()),
    share_tau_ge_0p8_over_all=float((taus >= 0.8).sum() / len(taus)),
    share_tau_le_0_over_defined=float((taus <= 0).sum() / taus.notna().sum()),
    share_tau_le_0_over_all=float((taus <= 0).sum() / len(taus)))
  S['C34_E4_audit'] = out


# ------------------------------------------------------------------------------------------ E8
def e8(ev, ep, eps, S):
  E = eps.merge(ep[EP + ['ARU_DSTAR', 'G_DSTAR', 'OCU_DSTAR', 'map_name']], on=EP, how='inner', suffixes=('_x', ''))
  E = E[E['n_events'] > 0].copy()
  u = ev.groupby(EP).agg(n_ev=('U_ok', 'size'), n_u_ok=('U_ok', 'sum')).reset_index()
  E = E.merge(u, on=EP, how='left')
  cov = E[E['EOU_covered'] == 1].copy()
  eid, sid = ids(cov)
  cov['d_future'] = cov['OCU_DSTAR'] - cov['EOU_total_edges']
  out = {}
  out['G4_check_EOU_le_OCU'] = int((cov['d_future'] < -1e-9).sum())
  r = both_ci(cov['d_future'], cov['ARU_DSTAR'], eid, sid)
  out['delta_future_rel_ARU'] = r
  # share of the episode-oracle saving that the myopic oracle captures = (ARU - OCU) / (ARU - EOU)
  num = cov['ARU_DSTAR'] - cov['OCU_DSTAR']; den = cov['ARU_DSTAR'] - cov['EOU_total_edges']
  out['share_captured_by_myopic'] = both_ci(num, den, eid, sid)
  out['episodes_covered'] = int(len(cov)); out['episodes_d_future_positive'] = int((cov['d_future'] > 1e-9).sum())
  out['d_future_quantiles_rel_ARU_episode'] = {str(q): float((cov['d_future'] / cov['ARU_DSTAR']).quantile(q))
                                               for q in [0.5, 0.9, 0.99, 1.0]}
  # breakdowns (exploratory; ratio of sums within the group)
  cov['ev_bin'] = pd.cut(cov['n_ev'], [0, 1, 2, 3, 5, 100], labels=['1', '2', '3', '4-5', '6+'])
  cov['uok_bin'] = pd.cut(cov['n_u_ok'], [-1, 0, 1, 2, 3, 6], labels=['0', '1', '2', '3', '4-6'])
  cov['len_q'] = pd.qcut(cov['ref_len'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
  cov['dhist_q'] = pd.qcut(cov['G_DSTAR'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
  bd = {}
  rows = []
  for f in ['R', 'map_type', 'blockage', 'size', 'ev_bin', 'uok_bin', 'len_q', 'dhist_q']:
    g = cov.groupby(f, observed=True)
    t = pd.DataFrame({'episodes': g.size(), 'delta_future_rel_ARU': g['d_future'].sum() / g['ARU_DSTAR'].sum(),
                      'myopic_gap': 1 - g['OCU_DSTAR'].sum() / g['ARU_DSTAR'].sum(),
                      'episode_gap': 1 - g['EOU_total_edges'].sum() / g['ARU_DSTAR'].sum()})
    bd[f] = j(t.to_dict(orient='index'))
    tt = t.reset_index().rename(columns={f: 'level'}); tt.insert(0, 'factor', f); rows.append(tt)
  pd.concat(rows).to_csv(os.path.join(T, 'e8_breakdowns.csv'), index=False)
  out['breakdowns'] = bd
  # episodes with a single successful repair event (or none) cannot have d_future > 0 except through history
  out['d_future_by_successes_note'] = (
    'with 0 successful repair events both oracles equal ARU (no decision). With exactly 1 success the two oracles '
    'can still differ: the myopic oracle compares the event costs only, the episode oracle also counts how the '
    'choice changes later D* Lite work (deferred updates and later fallbacks) through the shadow history.')
  # coverage sensitivity
  unc = E[E['EOU_covered'] != 1]
  ue, us = ids(E)
  out['coverage_sensitivity'] = dict(
    myopic_gap_all=1 - E['OCU_DSTAR'].sum() / E['ARU_DSTAR'].sum(),
    myopic_gap_covered=1 - cov['OCU_DSTAR'].sum() / cov['ARU_DSTAR'].sum(),
    myopic_gap_uncovered=1 - unc['OCU_DSTAR'].sum() / unc['ARU_DSTAR'].sum(),
    uncovered_episodes=int(len(unc)), uncovered_share_of_ARU_cost=float(unc['ARU_DSTAR'].sum() / E['ARU_DSTAR'].sum()),
    bound_note=('on uncovered episodes EOU is unknown; it lies in [0, OCU]. The covered-set value of delta_future '
                'cannot be extrapolated to them.'))
  top = cov.assign(rel=cov['d_future'] / cov['ARU_DSTAR']).nlargest(10, 'd_future')
  top[EP + ['map_name', 'n_ev', 'n_u_ok', 'ARU_DSTAR', 'OCU_DSTAR', 'EOU_total_edges', 'd_future', 'rel']].to_csv(
    os.path.join(T, 'e8_top_episodes.csv'), index=False)
  out['top10_share_of_total_d_future'] = float(top['d_future'].sum() / cov['d_future'].sum()) if cov['d_future'].sum() else None
  out['status'] = 'EXPLORATORY: v3 held-out data were already analysed; confirmatory only on E1 with a pre-registered margin'
  S['E8_value_of_future_information'] = out


def main():
  os.makedirs(T, exist_ok=True)
  tr = pd.read_csv(R('results', 'v3_events', 'full_train', 'events.csv'))
  ev = pd.read_csv(R('results', 'v3_events', 'full_eval', 'events.csv'))
  eps = pd.read_csv(R('results', 'v3_events', 'full_eval', 'episodes.csv'))
  c = v3_policy_costs(ev); ep = episode_table(ev, c)
  S = dict(status='post-hoc verification on existing v3 data; no experiment was run; no original file modified')
  c31(ep, eps, S); print('C31 done', flush=True)
  c32(tr, ev, ep, S); print('C32 done', flush=True)
  c33(tr, ev, S); print('C33 done', flush=True)
  c34(S); print('C34 done', flush=True)
  e8(ev, ep, eps, S); print('E8 done', flush=True)
  with open(os.path.join(OUT, 'cplus_checks_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(j(S), f, indent=1)


if __name__ == '__main__':
  main()
