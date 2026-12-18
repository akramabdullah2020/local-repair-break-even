"""Phase C-Audit: two additional analyses on existing data, added after the results were seen (exploratory).

  python scripts/phase_c_audit.py --out results/v3_phase_c

E7  Tewari (arXiv 2611.19663, Appendix B) versus the original and generalized break-even conditions.
    With sigma = 0, q_P = 1 and Delta = 0, Appendix B's repair premium is
        phi = q_R * c_P - c_R ,  q_R = 1 - p_fail ,
    and with c_R = C_L, c_P = C_G^D it is the original condition p_fail < 1 - C_L / C_G^D (kappa = 1).
    Our generalized condition replaces the fallback cost after a failure by C_G^F = kappa * C_G^D.
    This script (a) checks the reduction numerically, (b) re-scores it out of sample on the map-grouped
    split (this repeats H3a and is reported as a replication, not as a new result), (c) decomposes kappa
    into selection x history, and (d) measures when kappa flips the decision and what the flip costs.

E4  Edge evaluations versus wall-clock time on the frozen D3 stratified timing run (576 episodes x 12
    policies, one worker). Episode totals and per-event costs are kept apart; implementable policies and
    oracles are kept apart. Kendall tau-b and Spearman between the two rankings, with episode bootstrap.

Nothing here changes an original result file, a hypothesis or a decision rule.
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
from src.policies import break_even_components, generalized_break_even_table  # noqa: E402
from review_analyses import agree, wilson  # noqa: E402

CELL = ['map_type', 'size', 'R', 'blockage']
EPK = ['map_type', 'size', 'density', 'R', 'blockage', 'seed', 'cfg_index']
R = lambda *p: os.path.join(BASE, *p)  # noqa: E731
IMPL = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR',
        'K_DSTAR', 'A_DSTAR']
ORAC = ['ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'OCU_DSTAR']


def mcnemar_exact(a_ok, b_ok):
  a_ok = np.asarray(a_ok, bool); b_ok = np.asarray(b_ok, bool)
  b = int((a_ok & ~b_ok).sum()); c = int((~a_ok & b_ok).sum()); n = b + c
  p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
  return dict(only_first_correct=b, only_second_correct=c, p=p)


def tau_rho(a, b):
  t = stats.kendalltau(a, b, variant='b'); s = stats.spearmanr(a, b)
  return dict(n=int(len(a)), kendall_tau_b=float(t.statistic), kendall_p=float(t.pvalue),
              spearman_rho=float(s.statistic), spearman_p=float(s.pvalue))


# ------------------------------------------------------------------------------------------------ E7
def e7(tr, ev, T, S):
  out = {}; cells_all = []
  for rep in ['B', 'U']:
    for fb in ['astar', 'dstar']:
      key = f'{rep}_{fb}'; res = {}
      # (c) pooled kappa = selection x history (same definitions as the Phase A review, here on v3 data)
      for nm, df in [('train', tr), ('eval', ev)]:
        c = break_even_components(df, rep, fb); F = c['F'] == 1
        direct_raw = df['G_edges'] if fb == 'astar' else df['D_edges']
        sel = float(direct_raw[F].mean() / direct_raw.mean())
        kap = float(c['after'].sum() / F.sum() / c['direct'].mean())
        res[f'pooled_{nm}'] = dict(events=int(len(c)), p_fail=float(F.mean()), C_L=float(c['L'].mean()),
                                   C_GD=float(c['direct'].mean()), C_GF=float(c['after'].sum() / F.sum()),
                                   kappa=kap, kappa_selection=sel, kappa_history=kap / sel)
      Tt = generalized_break_even_table(tr, CELL, rep, fb); Tt = Tt[Tt['n'] >= 5]
      Ee = generalized_break_even_table(ev, CELL, rep, fb); Ee = Ee[Ee['n'] >= 5]
      both = Tt.join(Ee, lsuffix='_tr', rsuffix='_ev', how='inner')
      # (a) the Appendix-B special case, written in Tewari's notation and evaluated directly
      qR = 1 - both['p_fail_tr']; phi = qR * both['C_GD_tr'] - both['C_L_tr']
      tewari = phi > 0
      res['reduction_check'] = dict(
        cells=int(len(both)), tewari_equals_original_cells=float((tewari == both['pays_orig_tr']).mean()),
        note='phi = q_R c_P - c_R > 0  <=>  p_fail < 1 - C_L / C_G^D (sigma = 0, q_P = 1, Delta = 0)')
      # (b) out-of-sample replication of H3a
      truth = both['pays_true_ev']
      rules = {'tewari_special_case_kappa1': tewari, 'generalized': both['pays_gen_tr'],
               'train_winner': both['pays_true_tr']}
      res['out_of_sample'] = {k: agree(v, truth, both['n_ev']) for k, v in rules.items()}
      res['mcnemar_tewari_vs_generalized'] = mcnemar_exact(tewari == truth, both['pays_gen_tr'] == truth)
      res['generalized_equals_train_winner'] = float((both['pays_gen_tr'] == both['pays_true_tr']).mean())
      # cost of acting on each rule, scored on the held-out cells (events x cell mean)
      w = both['n_ev']
      cost = lambda d: float((np.where(d, both['RF_ev'], both['C_GD_ev']) * w).sum())  # noqa: E731
      base = float((both['C_GD_ev'] * w).sum()); best = float((np.minimum(both['RF_ev'], both['C_GD_ev']) * w).sum())
      res['acting_cost_rel_fallback_every_event'] = dict(
        {k: cost(v) / base for k, v in rules.items()}, cell_oracle=best / base,
        always_repair_first=cost(np.ones(len(both), bool)) / base)
      # (d) when kappa flips the decision, and what the flip costs
      flip = tewari != both['pays_gen_tr']
      fl = both[flip]
      gap_tr = (fl['p_fail_tr'] * (fl['kappa_tr'] - 1).abs() * fl['C_GD_tr']) / fl['C_GD_tr']
      cost_t = np.where(tewari[flip], fl['RF_ev'], fl['C_GD_ev']) * fl['n_ev']
      cost_g = np.where(both['pays_gen_tr'][flip], fl['RF_ev'], fl['C_GD_ev']) * fl['n_ev']
      res['flips'] = dict(
        cells=int(flip.sum()), share_cells=float(flip.mean()), eval_events=int(fl['n_ev'].sum()),
        share_eval_events=float(fl['n_ev'].sum() / w.sum()),
        kappa_train_in_flips=dict(min=float(fl['kappa_tr'].min()) if len(fl) else None,
                                  median=float(fl['kappa_tr'].median()) if len(fl) else None,
                                  max=float(fl['kappa_tr'].max()) if len(fl) else None),
        tewari_correct_in_flips=int((tewari[flip] == truth[flip]).sum()),
        generalized_correct_in_flips=int((both['pays_gen_tr'][flip] == truth[flip]).sum()),
        expected_cost_gap_train_median_share_of_CGD=float(gap_tr.median()) if len(fl) else None,
        eval_cost_tewari_minus_generalized_rel_fallback=float((cost_t.sum() - cost_g.sum()) / base),
        kappa_train_abs_dev_gt_0p10_cells=int(((both['kappa_tr'] - 1).abs() > 0.10).sum()),
        kappa_train_abs_dev_gt_0p10_and_flip=int((((both['kappa_tr'] - 1).abs() > 0.10) & flip).sum()),
        rule='flip iff p_fail lies between p*_gen = (C_GD - C_L)/C_GF and p*_orig = 1 - C_L/C_GD')
      res['kappa_cell_quantiles_train'] = {str(q): float(both['kappa_tr'].quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]}
      res['kappa_cell_by_R_train_median'] = {int(k): float(v) for k, v in both['kappa_tr'].groupby(level='R').median().items()}
      res['kappa_cell_by_blockage_train_median'] = {str(k): float(v) for k, v in
                                                     both['kappa_tr'].groupby(level='blockage').median().items()}
      b = both.reset_index(); b.insert(0, 'repair', rep); b.insert(1, 'fallback', fb)
      b['tewari_rule'] = tewari.values; b['flip'] = flip.values; cells_all.append(b)
      out[key] = res
  pd.concat(cells_all).to_csv(os.path.join(T, 'e7_cells.csv'), index=False)
  # replication check against the frozen H3a numbers (bounded repair)
  au = json.load(open(R('results/v3_audit/audit_summary.json'), encoding='utf-8'))['H3a_with_model_free']
  out['h3a_replication'] = {fb: dict(
    audit_original=au[fb]['original_p_star']['agreement'], e7_tewari=out[f'B_{fb}']['out_of_sample']['tewari_special_case_kappa1']['agreement'],
    audit_generalized=au[fb]['generalized_p_star_gen']['agreement'], e7_generalized=out[f'B_{fb}']['out_of_sample']['generalized']['agreement'])
    for fb in ['astar', 'dstar']}
  S['E7'] = out


# ------------------------------------------------------------------------------------------------ E4
def e4(T, S, n_boot=2000, seed=0):
  d = R('results/v3_resources/timing_d3')
  ep = pd.read_csv(os.path.join(d, 'episodes.csv')); ev = pd.read_csv(os.path.join(d, 'events.csv'))
  meta = json.load(open(os.path.join(d, 'metadata.json'), encoding='utf-8'))
  ep['eid'] = ep[EPK].astype(str).agg('|'.join, axis=1); ev['eid'] = ev[EPK].astype(str).agg('|'.join, axis=1)
  pols = IMPL + ORAC
  W_e = ep.pivot(index='eid', columns='policy', values='total_edges')[pols]
  W_m = ep.pivot(index='eid', columns='policy', values='total_ms')[pols]
  out = dict(source='results/v3_resources/timing_d3', protocol_sha256=meta.get('protocol_sha256'),
             workers=meta.get('workers'), episodes=int(len(W_e)), all_success=bool((ep['success'] == 1).all()))

  # --- episode level (same 576 episodes for every policy)
  rows = []
  for p in pols:
    e, m = W_e[p].values, W_m[p].values
    rows.append(dict(policy=p, kind='implementable' if p in IMPL else 'oracle',
                     edges_mean=e.mean(), edges_p50=np.percentile(e, 50), edges_p95=np.percentile(e, 95), edges_p99=np.percentile(e, 99),
                     ms_mean=m.mean(), ms_p50=np.percentile(m, 50), ms_p95=np.percentile(m, 95), ms_p99=np.percentile(m, 99),
                     ms_total_s=m.sum() / 1000, edges_total=e.sum(),
                     within_policy_spearman_edges_ms=float(stats.spearmanr(e, m).statistic)))
  et = pd.DataFrame(rows)
  for s in ['mean', 'p50', 'p95', 'p99']:
    et[f'rank_edges_{s}'] = et[f'edges_{s}'].rank(method='average')
    et[f'rank_ms_{s}'] = et[f'ms_{s}'].rank(method='average')
  et.to_csv(os.path.join(T, 'e4_episode_level.csv'), index=False)
  conc = {}
  for s in ['mean', 'p50', 'p95', 'p99']:
    for nm, sub in [('all12', pols), ('implementable9', IMPL)]:
      g = et[et['policy'].isin(sub)]
      conc[f'{nm}_{s}'] = tau_rho(g[f'edges_{s}'], g[f'ms_{s}'])
  out['episode_level_concordance'] = conc
  out['episode_level_table'] = et.round(4).to_dict(orient='records')
  # rank changes (implementable, mean)
  g = et[et['policy'].isin(IMPL)].copy()
  g['r_e'] = g['edges_mean'].rank(); g['r_m'] = g['ms_mean'].rank()
  out['episode_rank_changes_implementable_mean'] = g.loc[g['r_e'] != g['r_m'], ['policy', 'r_e', 'r_m']].to_dict(orient='records')
  # bootstrap over episodes (paired: the same resampled episodes for every policy)
  rng = np.random.default_rng(seed); idx = np.arange(len(W_e)); taus = {k: [] for k in ['all12', 'implementable9']}
  E_, M_ = W_e.values, W_m.values; ci = [pols.index(p) for p in IMPL]
  for _ in range(n_boot):
    b = rng.choice(idx, len(idx), replace=True)
    me, mm = E_[b].mean(0), M_[b].mean(0)
    taus['all12'].append(stats.kendalltau(me, mm, variant='b').statistic)
    taus['implementable9'].append(stats.kendalltau(me[ci], mm[ci], variant='b').statistic)
  out['episode_mean_tau_b_bootstrap'] = {k: dict(ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                                                 share_equal_to_1=float(np.mean(np.isclose(v, 1.0))))
                                         for k, v in taus.items()}
  # per-episode concordance across the 9 implementable policies (same episode, same cell)
  pe = []
  for eid in W_e.index:
    a, b = W_e.loc[eid, IMPL].values, W_m.loc[eid, IMPL].values
    pe.append(stats.kendalltau(a, b, variant='b').statistic)
  pe = np.array(pe)
  out['per_episode_tau_b_implementable'] = dict(median=float(np.nanmedian(pe)), q25=float(np.nanpercentile(pe, 25)),
                                                q75=float(np.nanpercentile(pe, 75)), share_ge_0p8=float(np.nanmean(pe >= 0.8)),
                                                share_le_0=float(np.nanmean(pe <= 0)))
  # by blockage type (episode means, implementable)
  bl = {}
  blk = ep.drop_duplicates('eid').set_index('eid')['blockage']
  for b_ in sorted(blk.unique()):
    ids = blk.index[blk == b_]
    bl[b_] = dict(episodes=int(len(ids)), **tau_rho(W_e.loc[ids, IMPL].mean().values, W_m.loc[ids, IMPL].mean().values))
  out['by_blockage_implementable_mean'] = bl

  # --- event level (per event; events differ between policies in closed loop)
  rows = []
  for p in pols:
    g = ev[ev['policy'] == p]
    rows.append(dict(policy=p, kind='implementable' if p in IMPL else 'oracle', events=len(g),
                     edges_mean=g['edges'].mean(), edges_p50=g['edges'].quantile(.5), edges_p95=g['edges'].quantile(.95),
                     edges_p99=g['edges'].quantile(.99), ms_mean=g['ms'].mean(), ms_p50=g['ms'].quantile(.5),
                     ms_p95=g['ms'].quantile(.95), ms_p99=g['ms'].quantile(.99), ms_max=g['ms'].max(),
                     zero_edge_events=int((g['edges'] == 0).sum()),
                     ms_in_zero_edge_events=float(g.loc[g['edges'] == 0, 'ms'].sum())))
  vt = pd.DataFrame(rows); vt.to_csv(os.path.join(T, 'e4_event_level.csv'), index=False)
  conc = {}
  for s in ['mean', 'p50', 'p95', 'p99']:
    for nm, sub in [('all12', pols), ('implementable9', IMPL)]:
      g = vt[vt['policy'].isin(sub)]
      conc[f'{nm}_{s}'] = tau_rho(g[f'edges_{s}'], g[f'ms_{s}'])
  out['event_level_concordance'] = conc
  out['event_level_table'] = vt.round(4).to_dict(orient='records')

  # --- why rankings differ: time per edge by action, uncharged time, measurement noise
  ev['ms_per_kedge'] = np.where(ev['edges'] > 0, ev['ms'] / ev['edges'] * 1000, np.nan)
  out['ms_per_1000_edges_by_action_median'] = {a: float(g['ms_per_kedge'].median()) for a, g in ev.groupby('action')}
  out['ms_per_1000_edges_by_policy_action_median'] = {f'{p}|{a}': float(g['ms_per_kedge'].median())
                                                      for (p, a), g in ev.groupby(['policy', 'action'])}
  sev = ev.groupby(['policy', 'eid'])[['ms', 'edges']].sum()
  rows = []
  for p in pols:
    s = sev.loc[p]; e = ep[ep['policy'] == p].set_index('eid')
    rows.append(dict(policy=p, share_ms_outside_blocking_events=float(1 - s['ms'].sum() / e['total_ms'].sum()),
                     share_edges_outside_blocking_events=float(1 - s['edges'].sum() / e['total_edges'].sum())))
  out['work_outside_blocking_events'] = rows
  # noise floor: ARU_DSTAR and ORACLE_U_DSTAR execute the same computation (identical edges per episode)
  a, o = W_m['ARU_DSTAR'], W_m['ORACLE_U_DSTAR']
  same_edges = bool((W_e['ARU_DSTAR'] == W_e['ORACLE_U_DSTAR']).all())
  rel = (o - a) / ((o + a) / 2)
  out['noise_floor_ARU_vs_ORACLE_U'] = dict(identical_edges_all_episodes=same_edges,
                                            ms_mean_ARU=float(a.mean()), ms_mean_ORACLE_U=float(o.mean()),
                                            median_abs_rel_diff=float(rel.abs().median()),
                                            p95_abs_rel_diff=float(rel.abs().quantile(.95)),
                                            share_ORACLE_U_slower=float((o > a).mean()),
                                            spearman_per_episode=float(stats.spearmanr(a, o).statistic))
  S['E4'] = out


def main():
  ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/v3_phase_c')
  ap.add_argument('--n-boot', type=int, default=2000); a = ap.parse_args()
  O = R(a.out); T = os.path.join(O, 'tables'); os.makedirs(T, exist_ok=True)
  S = dict(note='Phase C-Audit, exploratory analyses added after the results were seen; no new runs.')
  tr = pd.read_csv(R('results/v3_events/full_train/events.csv'))
  ev = pd.read_csv(R('results/v3_events/full_eval/events.csv'))
  e7(tr, ev, T, S)
  e4(T, S, n_boot=a.n_boot)

  def j(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else float(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, np.ndarray): return x.tolist()
    raise TypeError(type(x))
  with open(os.path.join(O, 'phase_c_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=j, allow_nan=False)
  print('wrote', O)


if __name__ == '__main__':
  main()
