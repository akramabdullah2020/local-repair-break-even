"""v3 protocol step 5: everything tuned on the TRAINING split only, saved before the held-out run.

  python scripts/fit_v3.py --train results/v3_events/full_train --out results/v3_events

Writes predictor.pkl / predictor.json (logistic failure model, tau, kappa_R) and choices.json
(budget multiplier m* minimising the cost of "budget-limited repair, then D* Lite" on training events).
"""
import argparse, hashlib, json, os, pickle, sys

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.policies import RepairPredictor, FEATURES  # noqa: E402

BUDGETS = (1, 4, 16)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--train', default='results/v3_events/full_train')
  ap.add_argument('--out', default='results/v3_events')
  a = ap.parse_args()
  tr = pd.read_csv(os.path.join(a.train, 'events.csv'))
  assert (tr['split'] == 'train').all(), 'fit on training seeds only'
  pred = RepairPredictor().fit(tr)
  with open(os.path.join(a.out, 'predictor.pkl'), 'wb') as f:
    pickle.dump(pred, f)
  info = dict(n_train_events=len(tr), tau=pred.tau, train_auc=round(roc_auc_score(1 - tr.B_ok, pred.p_fail(tr)), 4),
              features=FEATURES, c_l_by_R={int(k): round(v, 1) for k, v in pred.c_l.items()},
              kappa_R={int(k): round(v, 4) for k, v in pred.kappa_R.items()})
  with open(os.path.join(a.out, 'predictor.json'), 'w', encoding='utf-8') as f:
    json.dump(info, f, indent=2)
  cost = {}
  for m in BUDGETS:
    ex = tr[f'DK{m}_extra_edges'].fillna(0) if f'DK{m}_extra_edges' in tr else 0
    cost[m] = float((tr[f'K{m}_edges'] + (1 - tr[f'K{m}_ok']) * tr[f'DK{m}_edges'].fillna(0) + ex).sum())
  ref = float((tr['D_edges'] + tr['D_extra_edges'].fillna(0)).sum())
  m_star = min(cost, key=cost.get)
  proto = os.path.join(ROOT, 'docs', 'v3_protocol.md')
  choices = dict(budget_mult=int(m_star), budget_cost_vs_dstar_train={int(k): v / ref for k, v in cost.items()},
                 tau=pred.tau, kappa_R=info['kappa_R'], fitted_on=a.train, n_train_events=len(tr),
                 protocol_sha256=hashlib.sha256(open(proto, 'rb').read()).hexdigest() if os.path.exists(proto) else None)
  with open(os.path.join(a.out, 'choices.json'), 'w', encoding='utf-8') as f:
    json.dump(choices, f, indent=2)
  print(json.dumps(dict(info, **choices), indent=2))


if __name__ == '__main__':
  main()
