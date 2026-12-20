"""E1 supplement to the frozen analyze_cplus.py output (written after the E1 run; see the deviation log).

1. EOU coverage at caps 6 and 8 per group (requested by the user for the results report): episodes and the share of
   ARU_DSTAR, OCU_DSTAR and G_DSTAR cost carried by covered episodes. Cap-6 subset = covered with EOU_branches <= 64.
2. H3a-E (protocol 5.5): agreement of the break-even rules, v3 training cells -> E1 group G cells, exact McNemar,
   with the frozen v3 functions (analyze_v3 / src.policies) unchanged. DEVIATION: pre-registered but not implemented
   in the frozen analyze_cplus.py; implemented here after the E1 run with the v3 method as is.
3. EXPLORATORY (protocol 5.7): every family of P and N alone (H9 theta paired/closed, PRED/G_DSTAR, AR/G_DSTAR,
   MF_OBS/G_DSTAR, with B = 2,000 descriptive intervals); predictor AUC / ECE on E1 without recalibration;
   MF_OBS_FAM vs MF_OBS.
No result here changes a frozen decision. Writes results/cplus/e1_analysis/supplement.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
import analyze_cplus as ac  # noqa: E402
from analyze_v3 import CELL, ALPHA, mcnemar_exact  # noqa: E402
from review_analyses import agree, ece  # noqa: E402
from src.policies import generalized_break_even_table  # noqa: E402

EP = ac.EP
SEED_SUPP = 2026122001   # descriptive intervals of this supplement


def coverage(ep):
  out = {}
  for g, E in ep[ep['n_events'] > 0].groupby('group'):
    d = dict(episodes_with_events=int(len(E)))
    for cap, lim in [(6, 64), (8, 256)]:
      cov = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= lim)]
      d[f'cap{cap}'] = dict(covered=int(len(cov)), share_episodes=float(len(cov) / len(E)),
                            **{f'share_{p}_cost': float(cov[p].sum() / E[p].sum())
                               for p in ['ARU_DSTAR', 'OCU_DSTAR', 'G_DSTAR']})
    out[g] = d
  return out


def h3a(tr, ev):
  h3 = {}
  for fb in ['astar', 'dstar']:
    Tt = generalized_break_even_table(tr, CELL, 'B', fb); Tt = Tt[Tt['n'] >= 5]
    Ee = generalized_break_even_table(ev, CELL, 'B', fb); Ee = Ee[Ee['n'] >= 5]
    both = Tt.join(Ee, lsuffix='_tr', rsuffix='_ev', how='inner')
    truth = both['pays_true_ev']
    o_ok = both['pays_orig_tr'] == truth; g_ok = both['pays_gen_tr'] == truth
    m = mcnemar_exact(o_ok, g_ok)
    h3[fb] = dict(cells_train=int(len(Tt)), cells_e1=int(len(Ee)), cells_both=int(len(both)),
                  oos_original=agree(both['pays_orig_tr'], truth, both['n_ev']),
                  oos_generalized=agree(both['pays_gen_tr'], truth, both['n_ev']),
                  mcnemar_original_vs_generalized=m,
                  decision=('generalized predicts better' if (m['p'] < ALPHA and m['only_second_correct'] > m['only_first_correct'])
                            else 'no evidence that the generalized condition predicts better'))
  return h3


def per_family(ep, cl):
  rows = []
  w = cl.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first').reset_index()
  w = w.merge(ep[EP + ['group', 'family', 'cluster']], on=EP, how='inner')
  k = 0
  for (g, f), E in ep[ep['group'].isin(['P', 'N'])].groupby(['group', 'family']):
    W = w[(w['group'] == g) & (w['family'] == f)]
    r = dict(group=g, family=f, episodes=int(len(E)), clusters=int(E['cluster'].nunique()))
    for lab, a, b, T in [('theta_paired', 'PRED_DSTAR', 'MF_OBS_DSTAR', E), ('theta_closed', 'PRED_DSTAR', 'MF_OBS_DSTAR', W),
                         ('PRED_vs_G_paired', 'PRED_DSTAR', 'G_DSTAR', E), ('AR_vs_G_paired', 'AR_DSTAR', 'G_DSTAR', E),
                         ('MF_OBS_vs_G_paired', 'MF_OBS_DSTAR', 'G_DSTAR', E), ('K16_vs_G_paired', 'K16_DSTAR', 'G_DSTAR', E)]:
      cs = ac.cluster_sums(T, [a, b]); k += 1
      x, d = ac.boot(cs, a, b, ac.B_DESC, SEED_SUPP + k)
      r[lab] = dict(ratio=x, ci95=ac.ci(d))
    rows.append(r)
  return rows


def predictor_quality(evd):
  out = {}
  for g, E in evd.groupby('group'):
    if 'pred_p' not in E or E['pred_p'].isna().all():
      continue
    E = E[E['pred_p'].notna()]
    y = (1 - E['B_ok']).astype(int)
    out[g] = dict(events=int(len(E)), failure_rate=float(y.mean()),
                  auc=float(roc_auc_score(y, E['pred_p'])) if y.nunique() == 2 else None,
                  ece=float(ece(y, E['pred_p'])[0]))
  return out


def main():
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  ep, _ = ac.load_paired(os.path.join(BASE, 'results', 'cplus', 'e1_events'), ch)
  cl = ac.load_closed(os.path.join(BASE, 'results', 'cplus', 'e1_closed_loop'))
  evd = pd.read_csv(os.path.join(BASE, 'results', 'cplus', 'e1_events', 'events.csv'), low_memory=False)
  tr = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_train', 'events.csv'), low_memory=False)
  S = dict(status='supplement to the frozen analysis; see the docstring for what is pre-registered, deviation or exploratory')
  S['eou_coverage_cap6_cap8'] = coverage(ep)
  S['H3a_E_groupG_DEVIATION_post_run_implementation'] = h3a(tr, evd[evd['group'] == 'G'])
  S['EXPLORATORY_per_family'] = per_family(ep, cl)
  S['EXPLORATORY_predictor_quality'] = predictor_quality(evd)
  S['EXPLORATORY_MF_OBS_FAM_vs_MF_OBS'] = {g: float(E['MF_OBS_FAM_DSTAR'].sum() / E['MF_OBS_DSTAR'].sum())
                                           for g, E in ep.groupby('group')}
  S['EXPLORATORY_MF_OBS_share_repair'] = {g: float(E['MF_OBS_DSTAR_attempt'].mean())
                                          for g, E in ep.groupby('group')}
  with open(os.path.join(BASE, 'results', 'cplus', 'e1_analysis', 'supplement.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
  print(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


if __name__ == '__main__':
  main()
