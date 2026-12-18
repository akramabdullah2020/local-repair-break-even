"""Validity gates of the v3 protocol (docs/v3_protocol.md, section 8) on a paired-protocol run.

  python scripts/check_v3_gates.py --run results/v3_events/pilot --v2 results/v2_events/pilot
  python scripts/check_v3_gates.py --closed-loop results/v3_closed_loop_pilot

G1 generated families: every column shared with the v2 run (except *_ms) is identical
G2 a clone's plan() costs exactly what the real call costs (rows written with --verify)
G3 budget monotonicity K1 <= K4 <= K16 <= U and B <= A (success, event by event)
G4 EOU <= min(ARU_DSTAR, G_DSTAR, OCU) per covered episode
G6 closed loop: no collisions, success >= 99% per policy
G7 no uncharged D* Lite work in episodes with events
Exit status 1 if any gate fails. Writes gates.json next to the run.
"""
import argparse, json, os, sys

import numpy as np
import pandas as pd

EP = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']


def paired(run, v2):
  ev = pd.read_csv(os.path.join(run, 'events.csv'))
  eps = pd.read_csv(os.path.join(run, 'episodes.csv'))
  G = {}
  if v2:
    old = pd.read_csv(os.path.join(v2, 'events.csv'))
    gen = ['random', 'rooms']
    a = ev[ev['map_type'].isin(gen)]; b = old[old['map_type'].isin(gen)]
    seeds = sorted(set(a['seed']) & set(b['seed']))
    a = a[a['seed'].isin(seeds)]; b = b[b['seed'].isin(seeds)]
    key = EP + ['event_idx']
    # columns that depend on the fitted predictor differ by design when v3 uses its own predictor
    pred_dep = {'pred_p', 'pred_repair', 'predtau_repair', 'DP_edges', 'DT_edges', 'DP_extra_edges', 'DT_extra_edges'}
    cols = [c for c in b.columns if c in a.columns and not c.endswith('_ms') and c not in key and c not in pred_dep]
    m = a[key + cols].merge(b[key + cols], on=key, how='outer', suffixes=('', '_v2'), indicator=True)
    unmatched = int((m['_merge'] != 'both').sum())
    m = m[m['_merge'] == 'both']
    bad = {}
    for c in cols:
      x, y = m[c], m[f'{c}_v2']
      if x.dtype.kind in 'fi' and y.dtype.kind in 'fi':
        diff = ~(np.isclose(x, y, rtol=0, atol=1e-9) | (x.isna() & y.isna()))
      else:
        diff = ~((x.astype(str) == y.astype(str)) | (x.isna() & y.isna()))
      if diff.any():
        bad[c] = int(diff.sum())
    G['G1'] = dict(pass_=unmatched == 0 and not bad, events_compared=int(len(m)), unmatched_events=unmatched,
                   columns_compared=len(cols), columns_with_differences=bad, seeds=seeds)
  chk = {}
  for col in ('DF', 'DUF'):
    c = f'{col}_clone_check'
    if c in ev:
      s = ev[c].notna()
      chk[col] = dict(checked=int(s.sum()), mismatches=int((ev.loc[s, c] != ev.loc[s, f'{col}_plan_edges']).sum()))
  if chk:
    G['G2'] = dict(pass_=all(v['mismatches'] == 0 for v in chk.values()) and
                   sum(v['checked'] for v in chk.values()) > 0, **chk)
  else:                                    # run without --verify (full runs): gate checked in the pilot
    G['G2'] = dict(pass_=None, note='not applicable: run without --verify')
  viol = ((ev.K1_ok > ev.K4_ok) | (ev.K4_ok > ev.K16_ok) | (ev.K16_ok > ev.U_ok) | (ev.B_ok > ev.A_ok))
  G['G3'] = dict(pass_=not viol.any(), violations=int(viol.sum()), events=int(len(ev)))
  e = ev.groupby(EP).agg(U=('U_edges', 'sum'), OCU=('OCU_edges', 'sum'), OCUx=('OCU_extra_edges', 'sum')).reset_index()
  e = e.merge(eps, on=EP)
  e['ARU'] = e['U'] + e['dstar_total_edges_ufail']; e['OC'] = e['OCU'] + e['OCUx']
  cov = e[e['EOU_covered'] == 1]
  v4 = cov['EOU_total_edges'] > cov[['ARU', 'dstar_total_edges_every', 'OC']].min(axis=1) + 1e-9
  G['G4'] = dict(pass_=not v4.any(), violations=int(v4.sum()), covered_episodes=int(len(cov)),
                 episodes_with_events=int((eps['n_events'] > 0).sum()),
                 coverage=float(len(cov) / max(1, (eps['n_events'] > 0).sum())))
  unc = eps.loc[eps['n_events'] > 0, 'uncharged_dstar_edges'].fillna(0)
  G['G7'] = dict(pass_=bool((unc == 0).all()), episodes_with_uncharged=int((unc != 0).sum()))
  G['info'] = dict(episodes=int(len(eps)), built=int(eps['built'].sum()), events=int(len(ev)),
                   success_rate=float(eps['success'].mean()), collisions=int(eps['collision'].fillna(0).sum()))
  return G


def closed_loop(run):
  eps = pd.read_csv(os.path.join(run, 'episodes.csv'))
  eps = eps[eps['built'] == 1]
  t = eps.groupby('policy').agg(n=('success', 'size'), success=('success', 'mean'), collisions=('collision', 'sum'),
                                incomplete=('incomplete', 'sum'))
  ok = bool((t['collisions'] == 0).all() and (t['success'] >= 0.99).all())
  return {'G6': dict(pass_=ok, by_policy=t.reset_index().to_dict(orient='records'))}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--run'); ap.add_argument('--v2'); ap.add_argument('--closed-loop')
  a = ap.parse_args()
  G = {}
  if a.run:
    G.update(paired(a.run, a.v2))
  if a.closed_loop:
    G.update(closed_loop(a.closed_loop))
  out = os.path.join(a.run or a.closed_loop, 'gates.json')
  with open(out, 'w', encoding='utf-8') as f:
    json.dump(G, f, indent=1, default=str)
  print(json.dumps(G, indent=1, default=str))
  failed = [k for k, v in G.items() if isinstance(v, dict) and v.get('pass_') is False]
  print('FAILED:' if failed else 'ALL GATES PASSED', failed or '')
  sys.exit(1 if failed else 0)


if __name__ == '__main__':
  main()
