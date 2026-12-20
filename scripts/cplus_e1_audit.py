"""E1-Audit (requested by the user after the E1 results report). Existing data only: no rerun, no change to the frozen
protocol, hypotheses or parameters. Reads results/cplus/e1_events, e1_closed_loop, e1_analysis and v3 full_eval; uses
the frozen functions of analyze_cplus.py / analyze_v3.py. Every new comparison here is EXPLORATORY or an audit check.

  A  Holm re-computation from the stored p-values (F1-F4) and checks of S exclusion / denominators.
  B  ARU_DSTAR vs K16_DSTAR (closed loop: K_DSTAR) in both protocols: ratio and cluster CIs, path length, and the
     per-event work cap (distribution of per-event cost; worst case).                               [exploratory]
  C  OCU-vs-ARU gap on covered and uncovered episodes separately, caps 6 and 8, and the share of the total OCU
     saving carried by uncovered episodes.                                                          [audit]
  D  Leave-one-cluster-out sensitivity of H8 (point and one-sided 95% upper bound), caps 6 and 8, and the share of
     bootstrap draws with no positive cluster.                                                      [sensitivity]
  E  Delta needed on uncovered episodes for the full-sample value to reach the 1% margin.          [exploratory]
  F  H2-E difference from v3 at the common cap 6 (independent resampling, as H1-E).                 [completion]
  G  Unified closed-loop table (edges, path, success, collision) and an edges-vs-path Pareto analysis of the 10
     operational policies with bootstrap stability of the non-dominated set.                        [exploratory]
Writes results/cplus/e1_audit/audit.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import analyze_cplus as ac  # noqa: E402
from analyze_v3 import v3_policy_costs  # noqa: E402

EP = ac.EP
OUT = os.path.join(BASE, 'results', 'cplus', 'e1_audit')
SEED = 2026122100
B = ac.B_DESC
GI = {'G': 0, 'P': 10, 'N': 20, 'S': 30, 'V3': 40}
OPER_CL = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K_DSTAR',
           'A_DSTAR', 'MF_OBS_DSTAR']
REF_CL = ['ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'OCU_DSTAR', 'MF_OBS_FAM_DSTAR', 'MF_CELL_DSTAR']


def gap_parts(E, num, den):
  return float(1 - E[num].sum() / E[den].sum()) if E[den].sum() > 0 else None


# ----------------------------------------------------------------------------- A
def holm_check(S):
  out = {}
  for fam, rows in S['families_holm'].items():
    p = [r['p'] for r in rows]
    adj = ac.holm(p)
    out[fam] = dict(n=len(p), max_abs_diff=float(np.max(np.abs(np.asarray(adj) - [r['p_holm'] for r in rows]))),
                    groups=sorted({r['group'] for r in rows}))
  return out


# ----------------------------------------------------------------------------- B
def aru_vs_k16(ep, w, evd):
  res = {}
  for g in ['G', 'P', 'N', 'S']:
    gi = GI[g]
    E = ep[ep['group'] == g]; W = w[w['group'] == g]
    r = {}
    cs = ac.cluster_sums(E, ['ARU_DSTAR', 'K16_DSTAR'])
    x, d = ac.boot(cs, 'ARU_DSTAR', 'K16_DSTAR', B, SEED + 1 + gi)
    r['paired_ARU_over_K16'] = dict(ratio=x, ci95=ac.ci(d))
    cs = ac.cluster_sums(W, ['ARU_DSTAR', 'K_DSTAR'])
    x, d = ac.boot(cs, 'ARU_DSTAR', 'K_DSTAR', B, SEED + 2 + gi)
    r['closed_ARU_over_K'] = dict(ratio=x, ci95=ac.ci(d))
    cs = ac.cluster_sums(W, ['path_ARU_DSTAR', 'path_K_DSTAR'])
    x, d = ac.boot(cs, 'path_ARU_DSTAR', 'path_K_DSTAR', B, SEED + 3 + gi)
    r['closed_path_ARU_over_K'] = dict(ratio=x, ci95=ac.ci(d))
    # per-event work: cost of one event under each policy (repair attempt + fallback if it failed + deferred work)
    V = evd[evd['group'] == g]
    for pol in ['ARU_DSTAR', 'K16_DSTAR', 'G_DSTAR']:
      v = V[pol].values
      r[f'event_cost_{pol}'] = dict(mean=float(v.mean()), p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)),
                                    p999=float(np.percentile(v, 99.9)), max=float(v.max()))
    att_u, att_k = V['U_edges'].values, V['K16_edges'].values
    r['repair_attempt_work'] = dict(U_max=float(att_u.max()), K16_max=float(att_k.max()),
                                    U_p99=float(np.percentile(att_u, 99)), K16_p99=float(np.percentile(att_k, 99)),
                                    U_success=float(V['U_ok'].mean()), K16_success=float(V['K16_ok'].mean()),
                                    events=int(len(V)))
    # share of events where ARU's event cost exceeds K16's and the excess
    dd = V['ARU_DSTAR'].values - V['K16_DSTAR'].values
    r['events_ARU_costlier'] = dict(share=float((dd > 0).mean()), share_K16_costlier=float((dd < 0).mean()),
                                    sum_excess_ARU=float(dd[dd > 0].sum()), sum_excess_K16=float(-dd[dd < 0].sum()))
    res[g] = r
  return res


# ----------------------------------------------------------------------------- C, D, E
def coverage_parts(ep):
  res = {}
  for g in ['G', 'P', 'N', 'S']:
    E = ep[(ep['group'] == g) & (ep['n_events'] > 0)]
    r = {}
    for cap, lim in [(6, 64), (8, 256)]:
      cov = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= lim)]; unc = E.drop(cov.index)
      sav = E['ARU_DSTAR'] - E['OCU_DSTAR']
      r[f'cap{cap}'] = dict(
        gap_all=gap_parts(E, 'OCU_DSTAR', 'ARU_DSTAR'), gap_covered=gap_parts(cov, 'OCU_DSTAR', 'ARU_DSTAR'),
        gap_uncovered=gap_parts(unc, 'OCU_DSTAR', 'ARU_DSTAR'), episodes_covered=int(len(cov)),
        episodes_uncovered=int(len(unc)), ARU_share_uncovered=float(unc['ARU_DSTAR'].sum() / E['ARU_DSTAR'].sum()),
        OCU_saving_share_uncovered=float(sav[unc.index].sum() / sav.sum()),
        OCU_saving_total=float(sav.sum()))
    res[g] = r
  return res


def h8_stat(sub, seed, Bn=B):
  sub = sub.assign(d=sub['OCU_DSTAR'] - sub['EOU_total_edges'])
  cs = ac.cluster_sums(sub, ['d', 'ARU_DSTAR'])
  x, dr = ac.boot(cs, 'd', 'ARU_DSTAR', Bn, seed)
  return x, float(np.percentile(dr, 95)), dr, cs


def loco(ep):
  res = {}
  for g in ['G', 'P', 'N']:
    E = ep[(ep['group'] == g) & (ep['n_events'] > 0)]
    r = {}
    for cap, lim in [(6, 64), (8, 256)]:
      cov = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= lim)]
      x0, u0, dr, cs = h8_stat(cov, SEED + 100 + GI[g] + cap)
      pos = cs[cs['d'] > 1e-9].sort_values('d', ascending=False)
      pts, ups, worst = [], [], None
      for c in cs['cluster']:
        x, u, _, _ = h8_stat(cov[cov['cluster'] != c], SEED + 200 + GI[g] + cap, 1000)
        pts.append(x); ups.append(u)
        if worst is None or u > worst[1]:
          worst = (str(c), u, x)
      no_pos = cov[~cov['cluster'].isin(pos['cluster'])]
      xn, un, _, _ = h8_stat(no_pos, SEED + 300 + GI[g] + cap) if len(pos) else (x0, u0, None, None)
      # bootstrap draws where every resampled cluster has d = 0 (degenerate draw at zero)
      r[f'cap{cap}'] = dict(delta=x0, upper95=u0, clusters=int(len(cs)), positive_clusters=int(len(pos)),
                            top_cluster_share=float(pos['d'].iloc[0] / cs['d'].sum()) if len(pos) else None,
                            share_draws_exactly_zero=float((dr <= 1e-15).mean()),
                            loco_delta_min=float(min(pts)), loco_delta_max=float(max(pts)),
                            loco_upper95_max=float(max(ups)), loco_worst_cluster=worst[0],
                            loco_worst_delta=worst[2],
                            without_all_positive_clusters=dict(delta=xn, upper95=un))
    res[g] = r
  return res


def needed_uncovered(ep):
  res = {}
  for g in ['G', 'P', 'N']:
    E = ep[(ep['group'] == g) & (ep['n_events'] > 0)]
    r = {}
    for cap, lim in [(6, 64), (8, 256)]:
      cov = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= lim)]; unc = E.drop(cov.index)
      Dc = float((cov['OCU_DSTAR'] - cov['EOU_total_edges']).sum())
      A_all, A_unc, A_cov = float(E['ARU_DSTAR'].sum()), float(unc['ARU_DSTAR'].sum()), float(cov['ARU_DSTAR'].sum())
      need = (0.01 * A_all - Dc) / A_unc if A_unc > 0 else None
      r[f'cap{cap}'] = dict(delta_covered=Dc / A_cov, delta_needed_on_uncovered=need,
                            ratio_needed_to_covered=(need / (Dc / A_cov)) if Dc > 0 and need is not None else None,
                            full_sample_delta_if_uncovered_like_covered=(Dc + (Dc / A_cov) * A_unc) / A_all,
                            trivial_upper_bound_uncovered=float(unc['OCU_DSTAR'].sum() / A_unc) if A_unc > 0 else None,
                            note='Delta_unc = sum(OCU - EOU)/sum(ARU) on uncovered episodes; EOU unknown there')
    res[g] = r
  return res


# ----------------------------------------------------------------------------- F
def h2e_minus_v3(ep, v3):
  V = v3[(v3['n_events'] > 0) & (v3['EOU_covered'] == 1) & (v3['EOU_branches'] <= 64)]
  vs = ac.cluster_sums(V, ['EOU_total_edges', 'ARU_DSTAR'])
  res = {}
  for g in ['G', 'P', 'N']:
    E = ep[(ep['group'] == g) & (ep['n_events'] > 0) & (ep['EOU_covered'] == 1) & (ep['EOU_branches'] <= 64)]
    cs = ac.cluster_sums(E, ['EOU_total_edges', 'ARU_DSTAR'])
    r, dr = ac.boot(cs, 'EOU_total_edges', 'ARU_DSTAR', B, SEED + 400 + GI[g])
    rv, dv = ac.boot(vs, 'EOU_total_edges', 'ARU_DSTAR', B, SEED + 500 + GI[g])
    res[g] = dict(g2_e1=1 - r, g2_v3=1 - rv, diff=(1 - r) - (1 - rv), ci95=ac.ci((1 - dr) - (1 - dv)),
                  v3_episodes=int(len(V)), e1_episodes=int(len(E)))
  return res


# ----------------------------------------------------------------------------- G
def unified_and_pareto(w, cl):
  tab, par = {}, {}
  for g in ['G', 'P', 'N', 'S']:
    W = w[w['group'] == g]; C = cl[cl['group'] == g]
    rows = []
    for p in OPER_CL + REF_CL:
      c = C[C['policy'] == p]
      if p == 'G_DSTAR':
        x, d, x2, d2 = 1.0, np.ones(2), 1.0, np.ones(2)
      else:
        cs = ac.cluster_sums(W, [p, 'G_DSTAR']); x, d = ac.boot(cs, p, 'G_DSTAR', B, SEED + 600 + GI[g])
        cs2 = ac.cluster_sums(W, [f'path_{p}', 'path_G_DSTAR'])
        x2, d2 = ac.boot(cs2, f'path_{p}', 'path_G_DSTAR', B, SEED + 700 + GI[g])
      rows.append(dict(policy=p, kind='operational' if p in OPER_CL else 'reference', episodes=int(len(c)),
                       edges_per_episode=float(c['total_edges'].mean()), edges_vs_G_DSTAR=x, edges_ci95=ac.ci(d),
                       path_vs_G_DSTAR=x2, path_ci95=ac.ci(d2), success=float(c['success'].mean()),
                       collisions=int(c['collision'].sum()), incomplete=int(c['incomplete'].sum())))
    tab[g] = rows
    # Pareto on the 10 operational policies: minimise (edges, path); point estimate and bootstrap stability
    pts = {r['policy']: (r['edges_vs_G_DSTAR'], r['path_vs_G_DSTAR']) for r in rows if r['kind'] == 'operational'}
    nd = nondominated(pts)
    cols = OPER_CL + [f'path_{p}' for p in OPER_CL]
    cs = ac.cluster_sums(W, cols)
    rng = np.random.default_rng(SEED + 800 + GI[g]); cnt = {p: 0 for p in OPER_CL}; Bp = 1000
    fams = [f for f, _ in cs.groupby('family')]
    for _ in range(Bp):
      parts = []
      for f in fams:
        sub = cs[cs['family'] == f]; parts.append(sub.iloc[rng.integers(0, len(sub), len(sub))])
      s = pd.concat(parts)[cols].sum()
      q = {p: (s[p] / s['G_DSTAR'], s[f'path_{p}'] / s['path_G_DSTAR']) for p in OPER_CL}
      for p in nondominated(q):
        cnt[p] += 1
    dom = {p: [o for o in pts if o != p and dominates(pts[o], pts[p])] for p in pts}
    par[g] = dict(nondominated=sorted(nd, key=lambda p: pts[p][0]), dominated_by=dom,
                  bootstrap_share_nondominated={p: cnt[p] / Bp for p in OPER_CL})
  return tab, par


def dominates(a, b):
  return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def nondominated(pts):
  return [p for p in pts if not any(dominates(pts[o], pts[p]) for o in pts if o != p)]


def main():
  os.makedirs(OUT, exist_ok=True)
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  S = json.load(open(os.path.join(BASE, 'results', 'cplus', 'e1_analysis', 'cplus_summary.json'), encoding='utf-8'))
  ep, _ = ac.load_paired(os.path.join(BASE, 'results', 'cplus', 'e1_events'), ch)
  v3, _ = ac.load_paired(os.path.join(BASE, 'results', 'v3_events', 'full_eval'), ch, v3=True)
  cl = ac.load_closed(os.path.join(BASE, 'results', 'cplus', 'e1_closed_loop'))
  w = cl.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first')
  wp = cl.pivot_table(index=EP, columns='policy', values='path_len', aggfunc='first').add_prefix('path_')
  w = w.join(wp).reset_index().merge(ep[EP + ['group', 'family', 'cluster']], on=EP, how='inner')
  assert len(w) == len(ep) == 9472
  evd = pd.read_csv(os.path.join(BASE, 'results', 'cplus', 'e1_events', 'events.csv'), low_memory=False)
  c = v3_policy_costs(evd)
  evd = pd.concat([evd[['group', 'U_edges', 'U_ok', 'K16_edges', 'K16_ok']].reset_index(drop=True),
                   c[['ARU_DSTAR', 'K16_DSTAR', 'G_DSTAR']].reset_index(drop=True)], axis=1)
  # the paired episode totals must equal the sums of these per-event costs
  chk = {p: float(abs(evd.groupby('group')[p].sum() - ep.groupby('group')[p].sum()).max())
         for p in ['ARU_DSTAR', 'K16_DSTAR', 'G_DSTAR']}
  A = dict(status='E1-Audit on existing data; new comparisons are exploratory or sensitivity analyses')
  A['A_holm_recomputed'] = holm_check(S)
  A['A_event_to_episode_consistency_max_abs_diff'] = chk
  A['B_ARU_vs_K16_EXPLORATORY'] = aru_vs_k16(ep, w, evd)
  A['C_OCU_gap_covered_vs_uncovered'] = coverage_parts(ep)
  A['D_H8_leave_one_cluster_out_SENSITIVITY'] = loco(ep)
  A['E_delta_needed_on_uncovered_EXPLORATORY'] = needed_uncovered(ep)
  A['F_H2E_minus_v3_cap6_COMPLETION'] = h2e_minus_v3(ep, v3)
  tab, par = unified_and_pareto(w, cl)
  A['G_closed_loop_unified_table'] = tab
  A['G_pareto_edges_vs_path_EXPLORATORY'] = par
  with open(os.path.join(OUT, 'audit.json'), 'w', encoding='utf-8') as f:
    json.dump(A, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
  print('written', os.path.join(OUT, 'audit.json'))


if __name__ == '__main__':
  main()
