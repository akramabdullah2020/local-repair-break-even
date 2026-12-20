"""Phase C+ E2 model-free tables, fitted on v3 TRAINING events only (decisions D-3 and section 2).

Each table chooses, once per episode, between repair-first with bounded repair and D* Lite fallback (AR_DSTAR)
and D* Lite at every event (G_DSTAR): the action with the smaller summed training cost in the key wins.

  MF_OBS_DSTAR       primary operational rule. Key (size, R): both are known to the robot before it moves
                     (size = map extent, R = sensor range). Pooled over all v3 training families. No family,
                     no test group, no blockage type.
  MF_OBS_FAM_DSTAR   labelled sensitivity. Key (class, size, R), class = environment class assumed known from
                     the system configuration: random, rooms, room (room8/16/32, 64room), maze (maze512-*),
                     street. Families of no training class (bg512, wc3maps512, da2, dao) use MF_OBS.
  MF_CELL_DSTAR      analytical reference only (uses the blockage label, which the robot does not observe).
                     Key (map_type, size, R, blockage); map_types absent from training use the pooled
                     (size, R, blockage) key. Excluded from operational rankings and time conclusions.

Frozen rules: a key needs >= 5 training events (else missing); missing keys fall back along
CELL -> (size, R, blockage) -> G_DSTAR, FAM -> (size, R) -> G_DSTAR, OBS -> G_DSTAR; tie (equal summed cost)
-> G_DSTAR. Output: results/cplus/choices_e2.json (+ its SHA-256 in results/cplus/choices_e2.sha256).
Gate GE4 (training): table aggregation cost == executed paired-protocol episode sum, difference 0.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from src.policies import generalized_break_even_table  # noqa: E402
from analyze_v3 import v3_policy_costs, episode_table  # noqa: E402
from src.mf_rules import CLASS_OF, decide  # noqa: E402

MIN_EVENTS = 5
INPUTS = {
  'MF_OBS_DSTAR': ['size', 'R'],
  'MF_OBS_FAM_DSTAR': ['class (system configuration assumption)', 'size', 'R'],
  'MF_CELL_DSTAR': ['map_type', 'size', 'R', 'blockage (NOT observable: reference only)'],
  'PRED_DSTAR/PREDTAU_DSTAR/PREDGEN_DSTAR': ['11 belief features (risk_ratio, risk_prox, risk_bottle, n_invalid, '
                                             'invalid_span, splice_in_window, window_free, R, first_invalid, '
                                             'n_blocked_changed, n_changed)', 'size', 'dist_to_goal'],
}


def table(tr, keys):
  t = generalized_break_even_table(tr, keys, 'B', 'dstar')
  t = t[t['n'] >= MIN_EVENTS]
  rep = (t['RF'] * t['n']) < (t['C_GD'] * t['n'])        # strict: tie -> D* Lite
  return {('|'.join(str(x) for x in (k if isinstance(k, tuple) else (k,)))): bool(v) for k, v in rep.items()}, t


def main():
  out_dir = os.path.join(BASE, 'results', 'cplus'); os.makedirs(out_dir, exist_ok=True)
  trp = os.path.join(BASE, 'results', 'v3_events', 'full_train', 'events.csv')
  tr = pd.read_csv(trp)
  assert set(tr['split'].unique()) == {'train'}, 'training events only'
  tr['class'] = tr['map_type'].map(CLASS_OF)
  obs, t_obs = table(tr, ['size', 'R'])
  fam, t_fam = table(tr, ['class', 'size', 'R'])
  cell, t_cell = table(tr, ['map_type', 'size', 'R', 'blockage'])
  cellp, _ = table(tr, ['size', 'R', 'blockage'])
  choices = dict(
    fitted_on=os.path.relpath(trp, BASE).replace('\\', '/'),
    fitted_on_sha256=hashlib.sha256(open(trp, 'rb').read()).hexdigest(),
    training_seeds=sorted(int(s) for s in tr['seed'].unique()),
    action_pair=['AR_DSTAR (repair-first, bounded, D* Lite fallback)', 'G_DSTAR'],
    rules=dict(min_events=MIN_EVENTS, tie='G_DSTAR', missing_obs='G_DSTAR', missing_fam='MF_OBS',
               missing_cell='pooled (size,R,blockage) then G_DSTAR'),
    class_of=CLASS_OF, inputs=INPUTS,
    tables=dict(obs=obs, fam=fam, cell=cell, cell_pooled=cellp),
    counts=dict(obs=[sum(obs.values()), len(obs)], fam=[sum(fam.values()), len(fam)],
                cell=[sum(cell.values()), len(cell)], cell_pooled=[sum(cellp.values()), len(cellp)]))
  # GE4 on training: aggregation identity per rule
  c = v3_policy_costs(tr); ep = episode_table(tr, c)
  ep['class'] = ep['map_type'].map(CLASS_OF)
  ep['family'] = ep['map_type']
  ge4 = {}
  for name, keys in [('MF_OBS_DSTAR', ['size', 'R']), ('MF_OBS_FAM_DSTAR', ['class', 'size', 'R']),
                     ('MF_CELL_DSTAR', ['map_type', 'size', 'R', 'blockage'])]:
    Tt = generalized_break_even_table(tr, keys, 'B', 'dstar')
    dec_ev = [decide(choices, name, dict(zip(keys, k if isinstance(k, tuple) else (k,)))) for k in Tt.index]
    agg = float(np.where(dec_ev, Tt['RF'], Tt['C_GD']) @ Tt['n'])
    dec_ep = [decide(choices, name, dict(size=r.size, R=r.R, family=r.family, map_type=r.map_type, blockage=r.blockage))
              for r in ep.itertuples()]
    ex = float(np.where(dec_ep, ep['AR_DSTAR'], ep['G_DSTAR']).sum())
    ge4[name] = dict(aggregation=agg, executed=ex, difference=agg - ex, n_episodes=int(len(ep)),
                     share_episodes_repair=float(np.mean(dec_ep)))
  choices['GE4_training'] = ge4
  choices['GE4_pass'] = all(abs(v['difference']) < 1e-6 for v in ge4.values())
  p = os.path.join(out_dir, 'choices_e2.json')
  with open(p, 'w', encoding='utf-8') as f:
    json.dump(choices, f, indent=1, sort_keys=True)
  h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
  open(os.path.join(out_dir, 'choices_e2.sha256'), 'w').write(f'{h}  choices_e2.json\n')
  print(json.dumps(dict(counts=choices['counts'], GE4=ge4, pass_=choices['GE4_pass'], sha256=h), indent=1))


if __name__ == '__main__':
  main()
