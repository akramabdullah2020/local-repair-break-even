"""Paired event-level experiment runner (plan §7), parallel over CPU cores.

  python run_events.py --pilot                 # 10% pilot (checkpoint 2)
  python run_events.py --seeds 0 1 2 ... --out results/v2_events/full

Outputs in --out: events.csv (one row per blocking event, all strategies on the same state),
episodes.csv (one row per episode), metadata.json (settings + code fingerprint).
Seeds with seed % 10 < 3 form the TRAINING split (threshold tuning, predictor fitting);
all other seeds are the held-out EVALUATION split.

v3 protocol (docs/v3_protocol.md):
  python run_events.py --extended --map-split --seeds 0 1 2 --verify --out results/v3_events/pilot
  --extended   budget-limited / adaptive repair, generalized predictor rule, cost-aware oracles
  --map-split  Moving AI maps drawn only from the maps of the episode's split (map-level grouped split)
  --verify     also plan on a clone before every real fail/ufail shadow call (gate G2)
  --sample-mod M R   keep configurations whose index within a seed satisfies index % M == R

Phase C+ (docs/Phase_CPlus_Experimental_Protocol.md; defaults keep v3 behaviour unchanged):
  python run_events.py --extended --manifest results/cplus/e1_manifest_episodes.csv --groups G P N S \
      --predictor results/v3_events/predictor.pkl --eo-cap 6 --out results/cplus/e1_events
  --manifest   frozen E1 episode list (split = 'external'; source file and seed per episode)
  --eo-cap     cap of the episode oracle EOU (2^cap branches; v3: 6)
Every run also writes full SHA-256 fingerprints (fingerprints.json): src/**/*.py, run and analysis files,
manifest, choices, predictor, git HEAD and working-tree diff, pip freeze and hardware.
"""
import argparse, itertools, json, os, platform, sys, time
from datetime import datetime, timezone
from multiprocessing import Pool
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

SIZES = [50, 100, 150, 200]
DENSITIES = [0.05, 0.15, 0.25]          # used by 'random' and 'rooms'; Moving AI maps have their own
RADII = [3, 5, 8, 12]
BLOCKAGES = ['point', 'wall', 'barrier', 'multi']
GENERATED = ['random', 'rooms']
MOVINGAI = ['room8', 'room16', 'room32', 'maze4', 'maze8', 'maze16', 'street']


def configs(seeds, families):
  for mt in GENERATED:
    for size, dens, R, bl, sd in itertools.product(SIZES, DENSITIES, RADII, BLOCKAGES, seeds):
      yield dict(map_type=mt, size=size, density=dens, R=R, blockage=bl, seed=sd)
  for mt in families:
    for size, R, bl, sd in itertools.product(SIZES, RADII, BLOCKAGES, seeds):
      yield dict(map_type=mt, size=size, density=0.0, R=R, blockage=bl, seed=sd)


_PREDICTOR = None
_OPTS = {}


def _init_worker(predictor_path, opts=None):
  global _PREDICTOR, _OPTS
  _OPTS = opts or {}
  if predictor_path:
    import pickle
    with open(predictor_path, 'rb') as f:
      _PREDICTOR = pickle.load(f)


def protocol_fingerprint():
  import hashlib
  p = os.path.join(BASE_DIR, 'docs', 'v3_protocol.md')
  return hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None


def split_of(seed):
  return 'train' if seed % 10 < 3 else 'eval'


def build_scenario(cfg, map_split_opt=False):
  """Scenario of a configuration. Manifest entries (C+ E1) carry 'map_file' (relative to data/movingai) for
  Moving AI sources and an empty map_file for generated maps; v3 configurations carry none."""
  from src import scenarios_v2
  mf = cfg.get('map_file')
  if isinstance(mf, str) and mf:
    return scenarios_v2.build(cfg['map_type'], cfg['size'], cfg['density'], cfg['blockage'], cfg['seed'],
                              map_file=os.path.join(BASE_DIR, 'data', 'movingai', mf))
  if 'map_file' in cfg:                                  # manifest, generated family
    return scenarios_v2.build(cfg['map_type'], cfg['size'], cfg['density'], cfg['blockage'], cfg['seed'])
  return scenarios_v2.build(cfg['map_type'], cfg['size'], cfg['density'], cfg['blockage'], cfg['seed'],
                            map_split=split_of(cfg['seed']) if map_split_opt else None)


def cfg_split(cfg):
  return cfg['split'] if 'split' in cfg else split_of(cfg['seed'])


def run_one(cfg):
  from src.event_eval import evaluate_episode
  t = time.perf_counter()
  sc = build_scenario(cfg, _OPTS.get('map_split'))
  if sc is None:
    return [], dict(cfg, built=0)
  gm, s, g, ev, info = sc
  kw = {'eo_cap': _OPTS['eo_cap']} if _OPTS.get('eo_cap') is not None else {}
  rows, summ = evaluate_episode(gm, s, g, ev, cfg['R'], predictor=_PREDICTOR,
                                extended=_OPTS.get('extended', False), verify_clones=_OPTS.get('verify', False), **kw)
  key = dict(cfg, map_name=info['map_name'], ref_len=info['ref_len'], n_block_cells=info['n_block_cells'],
             split=cfg_split(cfg))
  for i, r in enumerate(rows):
    r.update(key, event_idx=i)
  summ.update(key, built=1, runtime_s=round(time.perf_counter() - t, 3))
  return rows, summ


def load_manifest(path, groups=None):
  """C+ E1 manifest rows as configurations (split = 'external')."""
  m = pd.read_csv(path, keep_default_na=False)
  if groups:
    m = m[m['group'].isin(groups)]
  assert (m['split'] == 'external').all() and m['episode_key'].is_unique
  cols = ['group', 'family', 'map_type', 'map_file', 'source_id', 'size', 'density', 'seed', 'R', 'blockage', 'split',
          'map_sha256_grid', 'episode_key']
  out = []
  for r in m[cols].to_dict(orient='records'):
    r['size'] = int(r['size']); r['R'] = int(r['R']); r['seed'] = int(r['seed']); r['density'] = float(r['density'])
    out.append(r)
  return out


def _sha(p):
  import hashlib
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


def full_fingerprints(extra=()):
  """Full SHA-256 of code, run and analysis files and given inputs, git state, environment and hardware."""
  import glob, subprocess
  files = sorted(set(glob.glob('src/**/*.py', root_dir=BASE_DIR, recursive=True)
                     + glob.glob('scripts/*.py', root_dir=BASE_DIR)
                     + [f for f in ['run_events.py', 'run_closed_loop.py', 'run.py', 'analyze_v3.py', 'analyze_cplus.py']
                        if os.path.exists(os.path.join(BASE_DIR, f))]))
  fp = {f.replace('\\', '/'): _sha(os.path.join(BASE_DIR, f)) for f in files}
  inputs = {}
  for p in extra:
    if p and os.path.exists(p):
      inputs[os.path.relpath(p, BASE_DIR).replace('\\', '/')] = _sha(p)
  def git(*a):
    try:
      return subprocess.run(['git', *a], cwd=BASE_DIR, capture_output=True, timeout=60).stdout
    except Exception:
      return b''
  import hashlib
  try:
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, timeout=120).stdout.decode()
  except Exception:
    freeze = ''
  hw = dict(cpu=platform.processor(), cpu_count=os.cpu_count(), machine=platform.machine())
  try:
    import ctypes
    class M(ctypes.Structure):
      _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong), ('a', ctypes.c_ulonglong),
                  ('b', ctypes.c_ulonglong), ('c', ctypes.c_ulonglong), ('d', ctypes.c_ulonglong), ('e', ctypes.c_ulonglong),
                  ('f', ctypes.c_ulonglong)]
    s = M(); s.l = ctypes.sizeof(M)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
      hw['ram_bytes'] = int(s.total)
  except Exception:
    pass
  return dict(code_sha256=fp, inputs_sha256=inputs, git_head=git('rev-parse', 'HEAD').decode().strip(),
              git_diff_sha256=hashlib.sha256(git('diff', '--binary', 'HEAD')).hexdigest(),
              git_status=git('status', '--porcelain', '--untracked-files=no').decode().splitlines(),
              python=platform.python_version(), executable=sys.executable, pip_freeze=freeze.splitlines(),
              hardware=hw, platform=platform.platform())


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--pilot', action='store_true', help='3 seeds (0,1,2) on all configurations')
  ap.add_argument('--seeds', type=int, nargs='+', default=None)
  ap.add_argument('--families', nargs='+', default=MOVINGAI)
  ap.add_argument('--out', default=None)
  ap.add_argument('--split', choices=['train', 'eval', 'all'], default='all',
                  help='keep only seeds of this split (seed %% 10 < 3 -> train)')
  ap.add_argument('--predictor', default=None, help='pickled RepairPredictor (fitted on train split)')
  ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
  ap.add_argument('--extended', action='store_true')
  ap.add_argument('--map-split', action='store_true')
  ap.add_argument('--verify', action='store_true')
  ap.add_argument('--sample-mod', type=int, nargs=2, default=None, metavar=('M', 'R'))
  ap.add_argument('--manifest', default=None, help='C+ E1 manifest CSV (split = external)')
  ap.add_argument('--groups', nargs='+', default=None, help='manifest groups to run (G P N S)')
  ap.add_argument('--eo-cap', type=int, default=None, help='EOU cap (2^cap branches); default as v3 (6)')
  a = ap.parse_args()
  seeds = a.seeds or ([0, 1, 2] if a.pilot else list(range(30)))
  if a.split != 'all':
    seeds = [sd for sd in seeds if split_of(sd) == a.split]
  out = a.out or os.path.join(BASE_DIR, 'results', 'v2_events', 'pilot' if a.pilot else 'full')
  os.makedirs(out, exist_ok=True)
  cfgs = []
  if a.manifest:
    for i, c in enumerate(load_manifest(a.manifest, a.groups)):
      if a.sample_mod is None or i % a.sample_mod[0] == a.sample_mod[1]:
        c['cfg_index'] = i; cfgs.append(c)
    seeds = sorted({c['seed'] for c in cfgs})
  else:
    for sd in seeds:
      for i, c in enumerate(configs([sd], a.families)):
        if a.sample_mod is None or i % a.sample_mod[0] == a.sample_mod[1]:
          c['cfg_index'] = i; cfgs.append(c)
  opts = dict(extended=a.extended, map_split=a.map_split, verify=a.verify)
  if a.eo_cap is not None:
    opts['eo_cap'] = a.eo_cap
  print(f'{len(cfgs)} episodes on {a.workers} workers -> {out}', flush=True)
  t = time.time(); rows, eps = [], []
  with Pool(a.workers, initializer=_init_worker, initargs=(a.predictor, opts)) as pool:
    for i, (r, s) in enumerate(pool.imap_unordered(run_one, cfgs, chunksize=4)):
      rows += r; eps.append(s)
      if (i + 1) % 200 == 0:
        print(f'  {i + 1}/{len(cfgs)} episodes, {len(rows)} events, {time.time() - t:.0f}s', flush=True)
  pd.DataFrame(rows).to_csv(os.path.join(out, 'events.csv'), index=False)
  pd.DataFrame(eps).to_csv(os.path.join(out, 'episodes.csv'), index=False)
  from run import code_fingerprint
  meta = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
              python=platform.python_version(), platform=platform.platform(),
              seeds=seeds, split=a.split, predictor=a.predictor, families=a.families, sizes=SIZES, densities=DENSITIES, radii=RADII,
              blockages=BLOCKAGES, n_episodes=len(eps), n_events=len(rows),
              runtime_s=round(time.time() - t, 1), code_sha256=code_fingerprint(),
              options=opts, sample_mod=a.sample_mod, protocol_sha256=protocol_fingerprint(),
              manifest=a.manifest, groups=a.groups, workers=a.workers)
  with open(os.path.join(out, 'metadata.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=2)
  fpp = full_fingerprints([a.manifest, a.predictor])
  with open(os.path.join(out, 'fingerprints.json'), 'w', encoding='utf-8') as f:
    json.dump(fpp, f, indent=1)
  print(f'done: {len(eps)} episodes, {len(rows)} events, {meta["runtime_s"]} s')


if __name__ == '__main__':
  main()
