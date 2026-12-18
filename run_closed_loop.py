"""Closed-loop validation runner (v3 protocol, docs/v3_protocol.md, sections 4 and 6).

  python run_closed_loop.py --seeds 3 4 5 6 7 --predictor results/v3_events/predictor.pkl \
      --choices results/v3_events/choices.json --out results/v3_closed_loop
  # latency (one worker, no other load), memory (tracemalloc):
  python run_closed_loop.py --seeds 3 4 --sample-mod-seed 4 --workers 1 --mode timing --out results/v3_resources/timing
  python run_closed_loop.py --seeds 3 --sample-mod 4 3 --workers 1 --mode memory --out results/v3_resources/memory

Every episode is built once (same scenario as run_events.py with --map-split) and run with every policy.
Outputs: episodes.csv (one row per episode x policy), events.csv (one row per blocking event x policy:
action, edges, ms), metadata.json.
"""
import argparse, json, os, platform, sys, time
from datetime import datetime, timezone
from multiprocessing import Pool

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import run_events  # noqa: E402

_ST = {}


def _init(predictor_path, opts):
  import pickle
  _ST['opts'] = opts
  _ST['pred'] = None
  if predictor_path:
    with open(predictor_path, 'rb') as f:
      _ST['pred'] = pickle.load(f)
  if opts['mode'] == 'memory':
    import tracemalloc
    tracemalloc.start()


def run_one(cfg):
  from src import scenarios_v2
  from src.closed_loop import run_policy, POLICIES, NEEDS_PREDICTOR
  o = _ST['opts']
  sc = scenarios_v2.build(cfg['map_type'], cfg['size'], cfg['density'], cfg['blockage'], cfg['seed'],
                          map_split=run_events.split_of(cfg['seed']))
  if sc is None:
    return [dict(cfg, built=0)], []
  gm, s, g, ev, info = sc
  key = dict(cfg, map_name=info['map_name'], split=run_events.split_of(cfg['seed']))
  eps, evs = [], []
  for pol in o['policies']:
    if pol in NEEDS_PREDICTOR and _ST['pred'] is None:
      continue
    probe = None
    if o['mode'] == 'memory':
      import tracemalloc
      tracemalloc.reset_peak(); base = tracemalloc.get_traced_memory()[0]
      probe = lambda: tracemalloc.get_traced_memory()[0] - base  # noqa: E731
    t = time.perf_counter()
    out, rows = run_policy(pol, gm, s, g, ev, cfg['R'], predictor=_ST['pred'], budget_mult=o['budget_mult'],
                           mem_probe=probe)
    if out is None:
      continue
    out['wall_s'] = time.perf_counter() - t
    if o['mode'] == 'memory':
      out['mem_peak'] = tracemalloc.get_traced_memory()[1] - base
    out.update(key, built=1)
    eps.append(out)
    for i, r in enumerate(rows):
      r.update(key, policy=pol, event_idx=i)
      evs.append(r)
  return eps, evs


def stratified_d3():
  """Deviation D3 (docs/v3_protocol.md): one episode per cell map_type x size x R x blockage (576 cells).
  Cell indices (f, s, r, b) follow the order of run_events.GENERATED + MOVINGAI, SIZES, RADII, BLOCKAGES.
  seed = 3 + (f + s + r + b) % 2 (held-out seeds 3/4, balanced within every factor level);
  generated families use density DENSITIES[(s + 2 r + b) % 3]; Moving AI families density 0."""
  fams = run_events.GENERATED + run_events.MOVINGAI
  out = []
  for f, mt in enumerate(fams):
    for si, size in enumerate(run_events.SIZES):
      for ri, R in enumerate(run_events.RADII):
        for bi, bl in enumerate(run_events.BLOCKAGES):
          sd = 3 + (f + si + ri + bi) % 2
          dens = run_events.DENSITIES[(si + 2 * ri + bi) % 3] if mt in run_events.GENERATED else 0.0
          cfg = dict(map_type=mt, size=size, density=dens, R=R, blockage=bl, seed=sd)
          idx = next(i for i, c in enumerate(run_events.configs([sd], run_events.MOVINGAI)) if c == cfg)
          cfg['cfg_index'] = idx; out.append(cfg)
  return out


def main():
  from src.closed_loop import POLICIES
  ap = argparse.ArgumentParser()
  ap.add_argument('--seeds', type=int, nargs='+', default=None)
  ap.add_argument('--families', nargs='+', default=run_events.MOVINGAI)
  ap.add_argument('--predictor', default=None)
  ap.add_argument('--choices', default=None, help='choices.json with budget_mult (fitted on training)')
  ap.add_argument('--budget-mult', type=int, default=None)
  ap.add_argument('--policies', nargs='+', default=POLICIES)
  ap.add_argument('--mode', choices=['outcomes', 'timing', 'memory'], default='outcomes')
  ap.add_argument('--sample-mod', type=int, nargs=2, default=None, metavar=('M', 'R'),
                  help='keep configurations with index %% M == R')
  ap.add_argument('--sample-mod-seed', type=int, default=None, metavar='M',
                  help='keep configurations with index %% M == seed %% M')
  ap.add_argument('--stratified-d3', action='store_true', help='D3 stratified sample (576 cells, seeds 3/4)')
  ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  bm = a.budget_mult
  if bm is None and a.choices:
    bm = json.load(open(a.choices, encoding='utf-8'))['budget_mult']
  if bm is None:
    raise SystemExit('give --budget-mult or --choices')
  cfgs = []
  if a.stratified_d3:
    cfgs = stratified_d3()
  for sd in ([] if a.stratified_d3 else a.seeds):
    for i, c in enumerate(run_events.configs([sd], a.families)):
      if a.sample_mod and i % a.sample_mod[0] != a.sample_mod[1]:
        continue
      if a.sample_mod_seed and i % a.sample_mod_seed != sd % a.sample_mod_seed:
        continue
      c['cfg_index'] = i; cfgs.append(c)
  os.makedirs(a.out, exist_ok=True)
  opts = dict(mode=a.mode, policies=a.policies, budget_mult=bm)
  print(f'{len(cfgs)} episodes x {len(a.policies)} policies on {a.workers} workers -> {a.out}', flush=True)
  t = time.time(); E, V = [], []
  with Pool(a.workers, initializer=_init, initargs=(a.predictor, opts)) as pool:
    for i, (e, v) in enumerate(pool.imap_unordered(run_one, cfgs, chunksize=2)):
      E += e; V += v
      if (i + 1) % 100 == 0:
        print(f'  {i + 1}/{len(cfgs)} episodes, {time.time() - t:.0f}s', flush=True)
  pd.DataFrame(E).to_csv(os.path.join(a.out, 'episodes.csv'), index=False)
  pd.DataFrame(V).to_csv(os.path.join(a.out, 'events.csv'), index=False)
  from run import code_fingerprint
  meta = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
              python=platform.python_version(), platform=platform.platform(), seeds=a.seeds,
              stratified_d3=a.stratified_d3,
              sample_mod=a.sample_mod, sample_mod_seed=a.sample_mod_seed, workers=a.workers, mode=a.mode,
              predictor=a.predictor, budget_mult=bm, policies=a.policies, n_episodes=len(cfgs),
              runtime_s=round(time.time() - t, 1), code_sha256=code_fingerprint(),
              protocol_sha256=run_events.protocol_fingerprint())
  with open(os.path.join(a.out, 'metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
  print(f'done in {meta["runtime_s"]} s')


if __name__ == '__main__':
  main()
