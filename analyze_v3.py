"""Analysis of the v3 experiments (docs/v3_protocol.md, section 7: hypotheses H1-H7).

  python analyze_v3.py --train results/v3_events/full_train --eval results/v3_events/full_eval \
      --closed-loop results/v3_closed_loop --timing results/v3_resources/timing \
      --memory results/v3_resources/memory --out results/v3_analysis

Event-level policy comparisons use the held-out split; the unit of analysis is the episode (per-episode
summed cost). Holm correction within two families: event-level comparisons, closed-loop comparisons.
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, 'scripts'))
from src.policies import exact_policy_costs, generalized_break_even_table  # noqa: E402
from review_analyses import (boot_ratio, episode_id, source_cluster, wilson, ece, calibration_slope,  # noqa: E402
                             agree, SURFACE, INK, INK2, SERIES, LAMBDAS)
from analyze_v2 import holm, rank_biserial  # noqa: E402

EP = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']
CELL = ['map_type', 'size', 'R', 'blockage']
BUDGETS = (1, 4, 16)
ALPHA = 0.05


# ------------------------------------------------------------------ policy costs per event
def v3_policy_costs(ev):
  c = exact_policy_costs(ev)
  x = lambda col: ev[col].fillna(0.0) if col in ev else 0.0   # noqa: E731
  fb = 1 - ev['B_ok']
  for m in BUDGETS:
    if f'K{m}_edges' in ev:
      c[f'K{m}_DSTAR'] = ev[f'K{m}_edges'] + (1 - ev[f'K{m}_ok']) * x(f'DK{m}_edges') + x(f'DK{m}_extra_edges')
  if 'A_edges' in ev:
    c['A_DSTAR'] = ev['A_edges'] + (1 - ev['A_ok']) * x('DA_edges') + x('DA_extra_edges')
  if 'predgen_repair' in ev:
    rep = ev['predgen_repair'] == 1
    c['PREDGEN_DSTAR'] = np.where(rep, ev['B_edges'] + fb * x('DG_edges'), x('DG_edges')) + x('DG_extra_edges')
  for k in ('OCU', 'OCB'):
    if f'{k}_edges' in ev:
      c[f'{k}_DSTAR'] = ev[f'{k}_edges'] + x(f'{k}_extra_edges')
  return c


def episode_table(ev, c):
  e = pd.concat([ev[EP + ['map_name']].reset_index(drop=True), c.reset_index(drop=True)], axis=1)
  g = e.groupby(EP)
  ep = g[list(c.columns)].sum()
  ep['map_name'] = g['map_name'].first()
  return ep.reset_index()


def wilcox(x, y):
  d = np.asarray(x) - np.asarray(y)
  if not (d != 0).any():
    return 1.0
  return float(stats.wilcoxon(x, y, zero_method='wilcox').pvalue)


def mcnemar_exact(a_ok, b_ok):
  a_ok = np.asarray(a_ok, bool); b_ok = np.asarray(b_ok, bool)
  b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum())
  n = b + c
  p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
  return dict(only_first_correct=b, only_second_correct=c, p=p)


def ratio_rows(ep, pols, ref='G_DSTAR'):
  eid = ep[EP].astype(str).agg('|'.join, axis=1)
  sid = np.where(ep['map_type'].isin(['random', 'rooms']), eid, ep['map_type'] + '/' + ep['map_name'])
  rows = []
  for p in pols:
    e = boot_ratio(ep[p], ep[ref], eid); s = boot_ratio(ep[p], ep[ref], sid, seed=1)
    rows.append(dict(policy=p, ratio=e['ratio'], ci_episode=[e['ci_low'], e['ci_high']],
                     ci_source_map=[s['ci_low'], s['ci_high']]))
  return pd.DataFrame(rows)


def gap_ci(ep, num, den, clusters, n_boot=2000, seed=0):
  """g = 1 - sum(num)/sum(den) with a cluster bootstrap."""
  r = boot_ratio(ep[num], ep[den], clusters, n_boot=n_boot, seed=seed)
  return dict(gap=1 - r['ratio'], ci=[1 - r['ci_high'], 1 - r['ci_low']])


# ------------------------------------------------------------------ main analysis
def event_level(tr, ev, eps, choices, T, S):
  c = v3_policy_costs(ev)
  ep = episode_table(ev, c)
  eid = ep[EP].astype(str).agg('|'.join, axis=1)
  pols = [p for p in ['G_ASTAR', 'G_DSTAR', 'AR_ASTAR', 'AR_DSTAR', 'ARU_ASTAR', 'ARU_DSTAR', 'RISK_DSTAR',
                      'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K1_DSTAR', 'K4_DSTAR', 'K16_DSTAR',
                      'A_DSTAR', 'ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'OCB_DSTAR', 'OCU_DSTAR'] if p in ep]
  rt = ratio_rows(ep, pols); rt.to_csv(os.path.join(T, 'policy_costs_vs_dstar.csv'), index=False)
  F = os.path.join(os.path.dirname(T), 'figures')
  r2 = rt[rt['policy'] != 'G_DSTAR'].sort_values('ratio')
  fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(r2) + 1.2))
  y = np.arange(len(r2))
  lo = r2['ci_source_map'].map(lambda c: c[0]).values; hi = r2['ci_source_map'].map(lambda c: c[1]).values
  new = r2['policy'].isin(['K1_DSTAR', 'K4_DSTAR', 'K16_DSTAR', 'A_DSTAR', 'PREDGEN_DSTAR', 'OCU_DSTAR', 'OCB_DSTAR'])
  ax.hlines(y, lo, hi, color=INK2, lw=1.4)
  ax.scatter(r2['ratio'], y, color=np.where(new, SERIES[1], SERIES[0]), s=28, zorder=3)
  ax.axvline(1.0, ls='--', color=INK2, lw=1)
  ax.set_yticks(y); ax.set_yticklabels(r2['policy'], fontsize=8); ax.set_xscale('log')
  ax.set_xlabel('Edge evaluations relative to D* Lite at every event (log; 95% CI, source-map clusters)')
  ax.set_title('Policy cost on held-out episodes, v3 (orange: new in v3)')
  fig.savefig(os.path.join(F, 'policy_costs_forest.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
  S['policy_ratio_vs_dstar'] = {r.policy: dict(ratio=r.ratio, ci_episode=r.ci_episode, ci_source_map=r.ci_source_map)
                                for r in rt.itertuples()}
  m = int(choices['budget_mult']); K = f'K{m}_DSTAR'
  tests = [('OCU_DSTAR', 'ARU_DSTAR', 'H1'), ('PREDGEN_DSTAR', 'PRED_DSTAR', 'H3b'),
           ('PREDGEN_DSTAR', 'PREDTAU_DSTAR', 'H3b'), (K, 'G_DSTAR', 'H4'), (K, 'AR_DSTAR', 'H4'),
           ('A_DSTAR', 'AR_DSTAR', 'H5'), ('A_DSTAR', 'G_DSTAR', 'H5'),
           ('AR_DSTAR', 'G_DSTAR', 'H7'), ('ARU_DSTAR', 'G_DSTAR', 'H7'), ('PRED_DSTAR', 'G_DSTAR', 'H7'),
           ('PREDTAU_DSTAR', 'G_DSTAR', 'H7'), ('G_DSTAR', 'G_ASTAR', 'H7'), ('OCB_DSTAR', 'ORACLE_DSTAR', 'H1')]
  rows = []
  for x, y, h in tests:
    if x in ep and y in ep:
      d = ep[x] - ep[y]
      rows.append(dict(hypothesis=h, policy=x, versus=y, ratio=float(ep[x].sum() / ep[y].sum()),
                       share_cheaper=float((d < 0).mean()), share_equal=float((d == 0).mean()),
                       share_costlier=float((d > 0).mean()), rank_biserial=rank_biserial(ep[x], ep[y]),
                       p=wilcox(ep[x], ep[y])))
  tt = pd.DataFrame(rows); tt['p_holm'] = holm(tt['p']); tt.to_csv(os.path.join(T, 'tests_event_level.csv'), index=False)
  S['tests_event_level'] = tt.to_dict(orient='records')

  # H1: myopic cost-aware oracle vs always unbounded repair
  h1 = gap_ci(ep, 'OCU_DSTAR', 'ARU_DSTAR', eid)
  h1['decision'] = ('within 5% of the myopic cost-aware oracle' if h1['ci'][1] < 0.05 else
                    'optimality claim not supported: report the gap')
  # exact counterfactual: successful unbounded repairs that cost more than calling D* Lite now
  ok = ev['U_ok'] == 1
  worse = ok & (ev['U_edges'] > ev['DUF_plan_edges'])
  loss = (ev['U_edges'] - ev['DUF_plan_edges'])[worse]; gain = (ev['DUF_plan_edges'] - ev['U_edges'])[ok & ~worse]
  h1['exact_share_success_costlier_than_dstar'] = float(worse.sum() / ok.sum())
  h1['exact_total_loss_over_total_gain'] = float(loss.sum() / gain.sum()) if gain.sum() else float('nan')
  h1['share_events_oracle_chose_dstar_when_repair_ok'] = float(((ev['OCU_choice'] == 0) & ok).sum() / ok.sum())
  okb = ev['B_ok'] == 1
  h1['bounded_exact_share_success_costlier'] = float((okb & (ev['B_edges'] > ev['DF_plan_edges'])).sum() / okb.sum())
  S['H1_myopic_oracle'] = h1

  # H2: episode-level oracle on covered episodes
  E = eps.merge(ep[EP + ['ARU_DSTAR', 'G_DSTAR', 'OCU_DSTAR']], on=EP, how='inner')
  with_ev = E[E['n_events'] > 0]
  cov = with_ev[with_ev['EOU_covered'] == 1].copy()
  cid = cov[EP].astype(str).agg('|'.join, axis=1)
  h2 = gap_ci(cov, 'EOU_total_edges', 'ARU_DSTAR', cid)
  h2['decision'] = ('within 5% of the episode-level oracle (covered episodes)' if h2['ci'][1] < 0.05 else
                    'optimality claim not supported at episode level: report the gap')
  h2.update(coverage=float(len(cov) / len(with_ev)), covered_episodes=int(len(cov)),
            myopic_gap_on_covered=gap_ci(cov, 'OCU_DSTAR', 'ARU_DSTAR', cid)['gap'],
            share_episodes_eou_below_aru=float((cov['EOU_total_edges'] < cov['ARU_DSTAR'] - 1e-9).mean()),
            eou_vs_dstar=float(cov['EOU_total_edges'].sum() / cov['G_DSTAR'].sum()),
            aru_vs_dstar_on_covered=float(cov['ARU_DSTAR'].sum() / cov['G_DSTAR'].sum()),
            aru_vs_dstar_on_uncovered=float(with_ev.loc[with_ev['EOU_covered'] != 1, 'ARU_DSTAR'].sum() /
                                            with_ev.loc[with_ev['EOU_covered'] != 1, 'G_DSTAR'].sum()))
  S['H2_episode_oracle'] = h2

  # H4 budget choice on training (reported) and all budgets on held-out
  S['H4_budget'] = dict(m_star=m, train_costs=choices['budget_cost_vs_dstar_train'],
                        eval_ratio={f'K{b}': S['policy_ratio_vs_dstar'].get(f'K{b}_DSTAR', {}).get('ratio')
                                    for b in BUDGETS},
                        eval_success_rate={f'K{b}': float(ev[f'K{b}_ok'].mean()) for b in BUDGETS},
                        u_success=float(ev['U_ok'].mean()), b_success=float(ev['B_ok'].mean()),
                        adaptive_success=float(ev['A_ok'].mean()),
                        adaptive_stage_shares=ev.loc[ev['A_ok'] == 1, 'A_stage'].value_counts(normalize=True).sort_index().to_dict())

  # H3a break-even on the map-grouped split
  h3 = {}
  rows = []
  for fb in ['astar', 'dstar']:
    Tt = generalized_break_even_table(tr, CELL, 'B', fb); Tt = Tt[Tt['n'] >= 5]
    Ee = generalized_break_even_table(ev, CELL, 'B', fb); Ee = Ee[Ee['n'] >= 5]
    both = Tt.join(Ee, lsuffix='_tr', rsuffix='_ev', how='inner')
    truth = both['pays_true_ev']
    o_ok = both['pays_orig_tr'] == truth; g_ok = both['pays_gen_tr'] == truth
    h3[fb] = dict(in_sample_original=agree(Ee['pays_orig'], Ee['pays_true'], Ee['n']),
                  in_sample_generalized_note='identity: 100% by construction, not evidence of predictive ability',
                  oos_original=agree(both['pays_orig_tr'], truth, both['n_ev']),
                  oos_generalized=agree(both['pays_gen_tr'], truth, both['n_ev']),
                  mcnemar_original_vs_generalized=mcnemar_exact(o_ok, g_ok))
    p = h3[fb]['mcnemar_original_vs_generalized']
    h3[fb]['decision'] = ('generalized predicts better' if (p['p'] < ALPHA and p['only_second_correct'] > p['only_first_correct'])
                          else 'no evidence that the generalized condition predicts better')
    b = both.reset_index(); b.insert(0, 'fallback', fb); rows.append(b)
  pd.concat(rows).to_csv(os.path.join(T, 'break_even_cells_oos_mapsplit.csv'), index=False)
  S['H3a_break_even_oos_mapsplit'] = h3

  # predictor quality on map-independent held-out data
  if 'pred_p' in ev:
    y = 1 - ev['B_ok']; e_, _, bins = ece(y, ev['pred_p']); a_, b_ = calibration_slope(y, ev['pred_p'])
    S['predictor_eval'] = dict(auc=float(roc_auc_score(y, ev['pred_p'])), brier=float(brier_score_loss(y, ev['pred_p'])),
                               ece=e_, calibration_intercept=a_, calibration_slope=b_,
                               auc_risk_v1=float(roc_auc_score(y, ev['risk'])))
    bins.to_csv(os.path.join(T, 'reliability_bins.csv'), index=False)

  # lambda trade-off including the new policies
  dl = lambda tag, gate=None: (ev[f'{tag}_dL'].fillna(0).clip(lower=0) * (ev[f'{tag}_ok'] == 1) *  # noqa: E731
                               (1 if gate is None else gate))
  dL = {'G_DSTAR': 0 * ev['B_ok'], 'AR_DSTAR': dl('B'), 'ARU_DSTAR': dl('U'), 'A_DSTAR': dl('A'),
        'ORACLE_DSTAR': dl('B'), 'ORACLE_U_DSTAR': dl('U'), 'OCU_DSTAR': dl('U', ev['OCU_choice'] == 1)}
  for b in BUDGETS:
    dL[f'K{b}_DSTAR'] = dl(f'K{b}')
  for flag, nm in [('pred_repair', 'PRED_DSTAR'), ('predtau_repair', 'PREDTAU_DSTAR'), ('predgen_repair', 'PREDGEN_DSTAR')]:
    if flag in ev:
      dL[nm] = dl('B', ev[flag] == 1)
  ref = c['G_DSTAR'].sum(); rows = []
  for p, d in dL.items():
    if p in c:
      r = dict(policy=p, edges_vs_dstar=float(c[p].sum() / ref), mean_dL_per_event=float(d.mean()))
      for lam in LAMBDAS:
        r[f'J_lambda_{lam}'] = float((c[p] + lam * d).sum() / ref)
      rows.append(r)
  pd.DataFrame(rows).to_csv(os.path.join(T, 'tradeoff_lambda.csv'), index=False)
  S['tradeoff_best_by_lambda'] = {lam: min(rows, key=lambda r: r[f'J_lambda_{lam}'])['policy'] for lam in LAMBDAS}
  return ep


def closed_loop(cl_dir, ep_event, choices, T, F, S):
  cl = pd.read_csv(os.path.join(cl_dir, 'episodes.csv'))
  cl = cl[cl['built'] == 1]
  pols = list(dict.fromkeys(cl['policy']))
  rows = []
  for p, g in cl.groupby('policy'):
    k = int(g['success'].sum()); n = len(g)
    rows.append(dict(policy=p, episodes=n, success=k / n, success_ci=wilson(k, n), collisions=int(g['collision'].sum()),
                     incomplete=int(g['incomplete'].sum()), reinit=int(g['reinit'].sum()),
                     mean_events=float(g['n_events'].mean())))
  out = pd.DataFrame(rows).set_index('policy')
  w = cl.pivot_table(index=EP, columns='policy', values='total_edges')
  L = cl.pivot_table(index=EP, columns='policy', values='path_len')
  w = w.dropna(); L = L.loc[w.index]
  ids = pd.Series(['|'.join(map(str, i)) for i in w.index], index=w.index)
  tests = []
  for p in pols:
    if p == 'G_DSTAR':
      continue
    r = boot_ratio(w[p], w['G_DSTAR'], ids.values)
    out.loc[p, 'edges_vs_dstar'] = r['ratio']; out.loc[p, 'edges_ci_low'] = r['ci_low']; out.loc[p, 'edges_ci_high'] = r['ci_high']
    out.loc[p, 'path_len_vs_dstar'] = float(L[p].sum() / L['G_DSTAR'].sum())
    out.loc[p, 'median_path_increase_pct'] = float(((L[p] - L['G_DSTAR']) / L['G_DSTAR'] * 100).median())
    tests.append(dict(policy=p, metric='total_edges', p=wilcox(w[p], w['G_DSTAR']), rank_biserial=rank_biserial(w[p], w['G_DSTAR'])))
    tests.append(dict(policy=p, metric='path_len', p=wilcox(L[p], L['G_DSTAR']), rank_biserial=rank_biserial(L[p], L['G_DSTAR'])))
  out.loc['G_DSTAR', ['edges_vs_dstar', 'path_len_vs_dstar']] = 1.0
  tt = pd.DataFrame(tests); tt['p_holm'] = holm(tt['p'])
  tt.to_csv(os.path.join(T, 'tests_closed_loop.csv'), index=False)
  out.reset_index().to_csv(os.path.join(T, 'closed_loop_summary.csv'), index=False)
  # cross-protocol: event-level ratios on the same episodes
  m = int(choices['budget_mult'])
  name = {p: p for p in pols}; name['K_DSTAR'] = f'K{m}_DSTAR'
  sub = ep_event.merge(pd.DataFrame(index=w.index).reset_index(), on=EP, how='inner')
  ev_ratio = {p: float(sub[name[p]].sum() / sub['G_DSTAR'].sum()) for p in pols if name[p] in sub}
  common = [p for p in pols if p in ev_ratio and p in out.index]
  cl_ratio = {p: float(out.loc[p, 'edges_vs_dstar']) for p in common}
  tau = stats.kendalltau([ev_ratio[p] for p in common], [cl_ratio[p] for p in common])
  S['closed_loop'] = dict(summary=out.reset_index().to_dict(orient='records'), tests=tt.to_dict(orient='records'),
                          kendall_tau=float(tau.statistic), kendall_p=float(tau.pvalue), episodes=int(len(w)),
                          event_level_ratio_same_episodes=ev_ratio, closed_loop_ratio=cl_ratio,
                          consistency=('consistent (tau >= 0.7)' if tau.statistic >= 0.7 else 'not consistent (tau < 0.7)'),
                          policies_below_99pct_success=[p for p in out.index if out.loc[p, 'success'] < 0.99])
  fig, ax = plt.subplots(figsize=(6.4, 5.2))
  ax.plot([0.4, 6], [0.4, 6], ls='--', color=INK2, lw=1)
  for p in common:
    ax.scatter(ev_ratio[p], cl_ratio[p], color=SERIES[0], s=30, zorder=3)
    ax.annotate(p, (ev_ratio[p], cl_ratio[p]), textcoords='offset points', xytext=(5, 3), fontsize=7.5, color=INK2)
  ax.set_xscale('log'); ax.set_yscale('log')
  ax.set_xlabel('Paired event-level protocol (work / D* Lite)'); ax.set_ylabel('Closed loop (work / D* Lite)')
  ax.set_title(f'Cross-protocol consistency (Kendall tau = {tau.statistic:.2f})')
  fig.savefig(os.path.join(F, 'cross_protocol.png'), dpi=200, bbox_inches='tight'); plt.close(fig)


def resources(timing, memory, T, S):
  R = {}
  if timing and os.path.exists(os.path.join(timing, 'events.csv')):
    ev = pd.read_csv(os.path.join(timing, 'events.csv'))
    t = ev.groupby('policy')['ms'].describe(percentiles=[0.5, 0.95, 0.99])[['count', '50%', '95%', '99%', 'max']]
    t.to_csv(os.path.join(T, 'latency_ms.csv'))
    R['latency_ms'] = t.reset_index().to_dict(orient='records')
    ep = pd.read_csv(os.path.join(timing, 'episodes.csv'))
    R['episode_wall_s_median'] = ep.groupby('policy')['wall_s'].median().to_dict()
    R['timing_meta'] = json.load(open(os.path.join(timing, 'metadata.json'), encoding='utf-8'))
  if memory and os.path.exists(os.path.join(memory, 'episodes.csv')):
    ep = pd.read_csv(os.path.join(memory, 'episodes.csv'))
    t = ep.groupby('policy').agg(peak_kib_median=('mem_peak', lambda s: s.median() / 1024),
                                 peak_kib_max=('mem_peak', lambda s: s.max() / 1024),
                                 retained_end_kib_median=('mem_end', lambda s: s.median() / 1024),
                                 retained_end_kib_max=('mem_end', lambda s: s.max() / 1024))
    t.to_csv(os.path.join(T, 'memory_kib.csv'))
    R['memory_kib'] = t.reset_index().to_dict(orient='records')
  S['resources'] = R


def compare_versions(S, T):
  v2 = pd.read_csv(os.path.join(BASE, 'results', 'v2_analysis', 'tables', 'policy_costs_vs_dstar.csv')).set_index('policy')
  A = json.load(open(os.path.join(BASE, 'results', 'v3_review', 'summary.json'), encoding='utf-8'))
  rows = []
  for p, d in S['policy_ratio_vs_dstar'].items():
    rows.append(dict(policy=p, v2=float(v2.loc[p, 'ratio_vs_dstar']) if p in v2.index else None,
                     phaseA=A['A3_oracles']['ratios_vs_dstar'].get(p), v3=d['ratio'],
                     v3_ci_source_map=d['ci_source_map']))
  t = pd.DataFrame(rows); t.to_csv(os.path.join(T, 'compare_v2_phaseA_v3.csv'), index=False)
  S['compare_v2_phaseA_v3'] = rows


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--train', default='results/v3_events/full_train')
  ap.add_argument('--eval', default='results/v3_events/full_eval')
  ap.add_argument('--choices', default='results/v3_events/choices.json')
  ap.add_argument('--closed-loop', default='results/v3_closed_loop')
  ap.add_argument('--timing', default='results/v3_resources/timing')
  ap.add_argument('--memory', default='results/v3_resources/memory')
  ap.add_argument('--out', default='results/v3_analysis')
  a = ap.parse_args()
  T = os.path.join(a.out, 'tables'); F = os.path.join(a.out, 'figures')
  os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
  tr = pd.read_csv(os.path.join(a.train, 'events.csv'))
  ev = pd.read_csv(os.path.join(a.eval, 'events.csv'))
  eps = pd.read_csv(os.path.join(a.eval, 'episodes.csv'))
  assert (tr['split'] == 'train').all() and (ev['split'] == 'eval').all()
  for fam in set(ev['map_type']) - {'random', 'rooms'}:
    assert not (set(tr.loc[tr.map_type == fam, 'map_name']) & set(ev.loc[ev.map_type == fam, 'map_name'])), fam
  choices = json.load(open(a.choices, encoding='utf-8'))
  S = dict(n_train_events=int(len(tr)), n_eval_events=int(len(ev)), n_eval_episodes=int(len(eps)),
           eval_success_rate=float(eps['success'].mean()), choices=choices)
  ep = event_level(tr, ev, eps, choices, T, S); print('event level done', flush=True)
  if a.closed_loop and os.path.exists(os.path.join(a.closed_loop, 'episodes.csv')):
    closed_loop(a.closed_loop, ep, choices, T, F, S); print('closed loop done', flush=True)
  resources(a.timing, a.memory, T, S)
  compare_versions(S, T)
  with open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
  print(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))[:6000])


if __name__ == '__main__':
  main()
