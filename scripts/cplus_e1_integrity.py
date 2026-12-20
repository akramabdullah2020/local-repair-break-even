"""E1 operational integrity (no hypothesis quantities): episode and key coverage against the frozen manifest, build
status, split label, uniqueness, cell constancy by episode_key, and the closed-loop run count per policy.
  python scripts/cplus_e1_integrity.py --paired results/cplus/e1_events [--closed results/cplus/e1_closed_loop]
Exit 1 on any failure. Writes integrity.json next to each run.
"""
import argparse
import json
import os
import sys

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EP = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']


def paired(d, man):
  eps = pd.read_csv(os.path.join(d, 'episodes.csv'), low_memory=False)
  ev = pd.read_csv(os.path.join(d, 'events.csv'), low_memory=False,
                   usecols=lambda c: c in set(EP + ['episode_key', 'family', 'group']))
  key = 'episode_key'
  out = dict(episodes=int(len(eps)), manifest_episodes=int(len(man)),
             missing_keys=int(len(set(man[key]) - set(eps[key]))), extra_keys=int(len(set(eps[key]) - set(man[key]))),
             duplicate_keys=int(eps[key].duplicated().sum()), duplicate_EP=int(eps.duplicated(EP).sum()),
             not_built=int((eps['built'] != 1).sum()), split_not_external=int((eps['split'] != 'external').sum()),
             episodes_with_events=int((eps['n_events'] > 0).sum()), events=int(len(ev)),
             events_keys_not_in_episodes=int(len(set(ev[key]) - set(eps[key]))),
             cell_span_max=int(ev.groupby(key)[['size', 'R', 'blockage', 'family', 'map_type']].nunique().max().max())
             if len(ev) else 1,
             by_group=eps.groupby('group').size().to_dict())
  out['pass_'] = (out['episodes'] == out['manifest_episodes'] and out['missing_keys'] == 0 and out['extra_keys'] == 0
                  and out['duplicate_keys'] == 0 and out['duplicate_EP'] == 0 and out['split_not_external'] == 0
                  and out['events_keys_not_in_episodes'] == 0 and out['cell_span_max'] == 1)
  return out


def closed(d, man):
  eps = pd.read_csv(os.path.join(d, 'episodes.csv'), low_memory=False)
  per = eps.groupby('policy').agg(runs=('episode_key', 'size'), keys=('episode_key', 'nunique'))
  out = dict(runs=int(len(eps)), expected_runs=int(len(man)) * 15, policies=int(len(per)),
             per_policy=per.reset_index().to_dict(orient='records'),
             missing_keys_any_policy=int(sum(len(set(man['episode_key']) - set(g['episode_key']))
                                             for _, g in eps.groupby('policy'))),
             duplicate_runs=int(eps.duplicated(['episode_key', 'policy']).sum()),
             not_built=int((eps['built'] != 1).sum()))
  if 'order_pos' in eps:
    out['order_is_permutation'] = bool(eps.groupby('episode_key')['order_pos'].apply(
      lambda s: sorted(s.tolist()) == list(range(len(s)))).all())
  out['pass_'] = (out['runs'] == out['expected_runs'] and out['policies'] == 15 and out['missing_keys_any_policy'] == 0
                  and out['duplicate_runs'] == 0 and out.get('order_is_permutation', True))
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--paired'); ap.add_argument('--closed')
  a = ap.parse_args()
  man = pd.read_csv(os.path.join(BASE, 'results', 'cplus', 'e1_manifest_episodes.csv'))
  ok = True
  for d, fn in [(a.paired, paired), (a.closed, closed)]:
    if not d:
      continue
    r = fn(d, man); ok &= r['pass_']
    with open(os.path.join(d, 'integrity.json'), 'w', encoding='utf-8') as f:
      json.dump(r, f, indent=1, default=str)
    print(d, json.dumps(r, indent=1, default=str))
  print('INTEGRITY PASS' if ok else 'INTEGRITY FAIL')
  sys.exit(0 if ok else 1)


if __name__ == '__main__':
  main()
