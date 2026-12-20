"""Closed-loop validation runner (v3 protocol, docs/v3_protocol.md, sections 4 and 6).

  python run_closed_loop.py --seeds 3 4 5 6 7 --predictor results/v3_events/predictor.pkl \
      --choices results/v3_events/choices.json --out results/v3_closed_loop
  # latency (one worker, no other load), memory (tracemalloc):
  python run_closed_loop.py --seeds 3 4 --sample-mod-seed 4 --workers 1 --mode timing --out results/v3_resources/timing
  python run_closed_loop.py --seeds 3 --sample-mod 4 3 --workers 1 --mode memory --out results/v3_resources/memory

Phase C+ (defaults keep v3 behaviour: fixed policy order, one repetition, v3 scenarios):
  python run_closed_loop.py --manifest results/cplus/e1_manifest_episodes.csv --groups G P N \
      --policies <v3 POLICIES + MF_OBS_DSTAR MF_OBS_FAM_DSTAR MF_CELL_DSTAR> --choices-e2 results/cplus/choices_e2.json \
      --order-seed 20261219 --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --out ...
  --order-seed S  random policy order per episode from (S, episode index); the order is recorded (order_pos)
  --reps N        run every policy N times per episode (timing repetitions; rep is recorded; not new episodes)
  --order-per-rep a fresh random order per repetition from (order seed, episode index, rep) (D-8 deviation)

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
  _ST['mf'] = None
  if opts.get('choices_e2'):
    with open(opts['choices_e2'], encoding='utf-8') as f:
      _ST['mf'] = json.load(f)
  _ST['pred'] = None
  if predictor_path:
    with open(predictor_path, 'rb') as f:
      _ST['pred'] = pickle.load(f)
  if opts['mode'] == 'memory':
    import tracemalloc
    tracemalloc.start()


def policy_order(policies, order_seed, idx, rep=0):
  """Fixed v3 order when order_seed is None; else a permutation from (order_seed, episode index).
  rep > 0 (only with --order-per-rep, D-8 deviation): a fresh permutation from (order_seed, episode index, rep);
  rep 0 keeps the (order_seed, episode index) permutation, so default runs are unchanged."""
  if order_seed is None:
    return list(policies)
  import numpy as np
  rng = np.random.default_rng([int(order_seed), int(idx)] + ([int(rep)] if rep else []))
  return [policies[i] for i in rng.permutation(len(policies))]


def mf_context(pol, cfg):
  from src.closed_loop import MF_CONTEXT
  fam = cfg.get('family', cfg['map_type'])
  full = dict(size=int(cfg['size']), R=int(cfg['R']), family=fam, map_type=cfg['map_type'], blockage=cfg['blockage'])
  return {k: full[k] for k in MF_CONTEXT[pol]}


def run_one(cfg):
  from src.closed_loop import run_policy, NEEDS_PREDICTOR, MF_POLICIES
  o = _ST['opts']
  sc = run_events.build_scenario(cfg, map_split_opt=True)
  if sc is None:
    return [dict(cfg, built=0)], []
  gm, s, g, ev, info = sc
  key = dict(cfg, map_name=info['map_name'], split=run_events.cfg_split(cfg))
  eps, evs = [], []
  order = policy_order(o['policies'], o.get('order_seed'), cfg.get('cfg_index', 0))
  if o.get('order_per_rep'):
    runs = [(pos, pol, rep) for rep in range(o.get('reps', 1))
            for pos, pol in enumerate(policy_order(o['policies'], o.get('order_seed'), cfg.get('cfg_index', 0), rep))]
  else:
    runs = [(pos, pol, rep) for rep in range(o.get('reps', 1)) for pos, pol in enumerate(order)]
  for pos, pol, rep in runs:
    if pol in NEEDS_PREDICTOR and _ST['pred'] is None:
      continue
    if pol in MF_POLICIES and _ST.get('mf') is None:
      continue
    probe = None
    if o['mode'] == 'memory':
      import tracemalloc
      tracemalloc.reset_peak(); base = tracemalloc.get_traced_memory()[0]
      probe = lambda: tracemalloc.get_traced_memory()[0] - base  # noqa: E731
    t = time.perf_counter()
    mfk = dict(mf_choices=_ST['mf'], mf_ctx=mf_context(pol, cfg)) if pol in MF_POLICIES else {}
    out, rows = run_policy(pol, gm, s, g, ev, cfg['R'], predictor=_ST['pred'], budget_mult=o['budget_mult'],
                           mem_probe=probe, **mfk)
    if out is None:
      continue
    out['wall_s'] = time.perf_counter() - t
    if o.get('order_seed') is not None or o.get('reps', 1) > 1:
      out['order_pos'] = pos; out['rep'] = rep
    if o['mode'] == 'memory':
      out['mem_peak'] = tracemalloc.get_traced_memory()[1] - base
    out.update(key, built=1)
    eps.append(out)
    for i, r in enumerate(rows):
      r.update(key, policy=pol, event_idx=i)
      if o.get('reps', 1) > 1:
        r['rep'] = rep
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
  ap.add_argument('--manifest', default=None, help='C+ E1 manifest CSV')
  ap.add_argument('--groups', nargs='+', default=None)
  ap.add_argument('--choices-e2', default=None, help='results/cplus/choices_e2.json (MF table policies)')
  ap.add_argument('--order-seed', type=int, default=None)
  ap.add_argument('--reps', type=int, default=1)
  ap.add_argument('--order-per-rep', action='store_true',
                  help='D-8: a fresh random policy order for every repetition (rep 0 = the --order-seed order)')
  a = ap.parse_args()
  bm = a.budget_mult
  if bm is None and a.choices:
    bm = json.load(open(a.choices, encoding='utf-8'))['budget_mult']
  if bm is None:
    raise SystemExit('give --budget-mult or --choices')
  cfgs = []
  if a.stratified_d3:
    cfgs = stratified_d3()
  if a.manifest:
    for i, c in enumerate(run_events.load_manifest(a.manifest, a.groups)):
      if a.sample_mod and i % a.sample_mod[0] != a.sample_mod[1]:
        continue
      c['cfg_index'] = i; cfgs.append(c)
  for sd in ([] if (a.stratified_d3 or a.manifest) else a.seeds):
    for i, c in enumerate(run_events.configs([sd], a.families)):
      if a.sample_mod and i % a.sample_mod[0] != a.sample_mod[1]:
        continue
      if a.sample_mod_seed and i % a.sample_mod_seed != sd % a.sample_mod_seed:
        continue
      c['cfg_index'] = i; cfgs.append(c)
  os.makedirs(a.out, exist_ok=True)
  opts = dict(mode=a.mode, policies=a.policies, budget_mult=bm, choices_e2=a.choices_e2, order_seed=a.order_seed,
              reps=a.reps, order_per_rep=a.order_per_rep)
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
              protocol_sha256=run_events.protocol_fingerprint(), manifest=a.manifest, groups=a.groups,
              choices_e2=a.choices_e2, order_seed=a.order_seed, reps=a.reps, order_per_rep=a.order_per_rep)
  with open(os.path.join(a.out, 'metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
  with open(os.path.join(a.out, 'fingerprints.json'), 'w', encoding='utf-8') as f:
    json.dump(run_events.full_fingerprints([a.manifest, a.predictor, a.choices, a.choices_e2]), f, indent=1)
  print(f'done in {meta["runtime_s"]} s')


if __name__ == '__main__':
  main()
