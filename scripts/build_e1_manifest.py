"""Phase C+ E1 manifest (decisions D-1, D-2 and section 1). Deterministic; uses map geometry only.
No policy is run and no policy cost or success enters any choice.

Groups
  G  generated maps (random, rooms), new seeds 1000-1009; cluster = (map_type, size, density, seed) because the
     generated map, start and goal are shared by every R and blockage of that tuple (generated_cluster_check.json)
  P  never-used Moving AI generator settings: maze512-1, maze512-2, maze512-32, 64room (10 files each)
  N  new families: bg512, wc3maps512, da2 (20 independent sources each; dao replaces da2 only if da2 has < 20)
  S  descriptive only: the two unused street_256 cities (NewYork_2, Shanghai_0)

Pre-specified rules (frozen with the protocol)
  ND  near-duplicate / same-location, union-find within the candidate pool and against every previously used
      or locally present study map:
        (a) identical occupancy grid hash;
        (b) containment: smaller grid A inside larger grid B (both dimensions) at the best integer offset (FFT over
            all offsets). Game / city maps: Cohen's kappa >= 0.75 on obstacle/free. Synthetic generator maps (both
            from the Moving AI maze or room generators): at most 1 % of cells differ (see revision note R2);
        (c) thumbnails, only for grids of DIFFERENT shape (resolution variants): both grids averaged to 64 x 64
            occupancy fractions, aspect ratios within 10 %, both non-constant, Pearson r >= 0.90;
        (d) names (location variants): tokens split on '_', variant tokens {n, g, c, f, b, a2, a3} removed; two maps
            of one family are the same location when one stem is a string prefix of the other and they share the
            first token, with at least two tokens in the shorter stem.
      A cluster counts as ONE independent source. A candidate that is ND to a previously used map is excluded.
      ND is computed only among files that meet the size condition of EL (both dimensions >= 200): smaller files
      can never be selected, and the best-offset kappa of a tiny map inside a large one is inflated, so they must
      not link two large maps transitively (rule refined 2026-12-19 before any selection output existed).
      Revision R2 (2026-12-19, after the first complete run had shown geometry outputs only; no policy was run):
        - bug: kappa of two constant thumbnails was returned as 1.0; nearest-neighbour thumbnails alias periodic
          maze/room lattices into constant images, so every maze512-1 file matched every 8room file (kappa 1.0).
          Thumbnails now use area averages, apply only to different shapes, and a degenerate comparison never
          matches.
        - calibration: whole-map kappa is inflated by the fixed lattice that every draw of a synthetic generator
          shares (independent 8room draws: kappa 0.85-0.86; maze draws ~0.51), so kappa cannot separate
          independent draws from duplicates there. For synthetic pairs the criterion is raw disagreement <= 1 %
          (64room files 002/006/007/008/009 differ in 0.06 % of cells: near-duplicates). Game maps keep 0.75.
  EL  eligibility of a file: parses; height >= 200 and width >= 200 (crop to every size without rescaling);
      for every size s in {50,100,150,200} and blockage b in {point,wall,barrier,multi} scenarios_v2.build with
      map_file and seed = scen_seed(grid, s) returns a scenario whose grid is s x s and whose largest free
      4-connected component covers >= 0.3 s^2. Any failure makes the file ineligible (no retries beyond
      build()'s own max_tries=20; no replacement of a single cell).
  SEL a cluster is eligible if it has an eligible member; its representative is the eligible member with the
      smallest grid SHA-256. Clusters are ordered by the representative's grid SHA-256 and the first k are
      taken (N: k = 20 per family; P: every eligible cluster, at most 10, shortfall reported and not a GE1 failure when
      every file was checked (R2); S: both, descriptive).
  KEY episode key = group|family|source(grid sha 16)|size|density|seed|R|blockage ; split = 'external'.

  python scripts/build_e1_manifest.py            -> results/cplus/e1_manifest.json, e1_manifest_episodes.csv,
                                                    e1_map_audit.csv
"""
import hashlib
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from src import scenarios_v2  # noqa: E402
from src.movingai import load_map, largest_component, family_files, FAMILIES  # noqa: E402

OUT = os.path.join(BASE, 'results', 'cplus')
MAPDIR = os.path.join(BASE, 'data', 'movingai')
SIZES = [50, 100, 150, 200]
RADII = [3, 5, 8, 12]
BLOCKAGES = ['point', 'wall', 'barrier', 'multi']
DENSITIES = [0.05, 0.15, 0.25]
G_SEEDS = list(range(1000, 1010))
KAPPA = 0.75
VARIANT_TOKENS = {'n', 'g', 'c', 'f', 'b', 'a2', 'a3'}
P_SETS = {'maze512-1': ('maze', 'maze512-1-'), 'maze512-2': ('maze', 'maze512-2-'),
          'maze512-32': ('maze', 'maze512-32-'), '64room': ('room', '64room_')}
N_FAMS = ['bg512', 'wc3maps512', 'da2']
N_FALLBACK = 'dao'
S_FILES = ['street/NewYork_2_256.map', 'street/Shanghai_0_256.map']
N_PER_FAMILY = 20


def grid_sha(g):
  return hashlib.sha256(np.ascontiguousarray(g, np.int8).tobytes() + str(g.shape).encode()).hexdigest()


def file_sha(p):
  return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def scen_seed(gsha, size):
  return int(hashlib.sha256(f'{gsha}|{size}'.encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


SYNTH_FOLDERS = ('maze', 'room')
MAX_DISAGREE_SYNTH = 0.01
PEARSON_THUMB = 0.90


def kappa(po, pa, pb):
  """Cohen's kappa; a degenerate comparison (expected agreement 1) returns -inf so that it never matches."""
  pe = pa * pb + (1 - pa) * (1 - pb)
  return (po - pe) / (1 - pe) if pe < 1 - 1e-12 else float('-inf')


def containment(A, B):
  """A (smaller) against every same-size window of B: (max kappa, max raw agreement)."""
  if A.shape == B.shape:
    po = float((A == B).mean())
    return kappa(po, float(A.mean()), float(B.mean())), po
  a = A.astype(np.float64); b = B.astype(np.float64)
  h, w = a.shape; n = h * w
  ab = fftconvolve(b, a[::-1, ::-1], mode='valid')
  ii = np.pad(b, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
  sb = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
  sa = a.sum()
  po = (n - sa - sb + 2 * np.rint(ab)) / n
  pa = sa / n; pb = sb / n
  pe = pa * pb + (1 - pa) * (1 - pb)
  k = np.where(pe < 1 - 1e-12, (po - pe) / np.where(pe < 1 - 1e-12, 1 - pe, 1), -np.inf)
  return float(k.max()), float(po.max())


def containment_kappa(A, B):
  """max kappa of A (smaller) against every same-size window of B; A must fit inside B."""
  if A.shape == B.shape:
    return kappa(float((A == B).mean()), float(A.mean()), float(B.mean()))
  a = A.astype(np.float64); b = B.astype(np.float64)
  h, w = a.shape; n = h * w
  ab = fftconvolve(b, a[::-1, ::-1], mode='valid')                 # sum of a*b per offset
  ii = np.pad(b, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
  sb = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]       # window sums of b
  sa = a.sum()
  po = (n - sa - sb + 2 * np.rint(ab)) / n
  pa = sa / n; pb = sb / n
  pe = pa * pb + (1 - pa) * (1 - pb)
  k = np.where(pe < 1, (po - pe) / np.where(pe < 1, 1 - pe, 1), 1.0)
  return float(k.max())


def thumb(g, n=64):
  """64 x 64 area-averaged occupancy fractions (no aliasing of periodic lattices)."""
  ys = (np.arange(n) * g.shape[0] / n).astype(int); xs = (np.arange(n) * g.shape[1] / n).astype(int)
  s = np.add.reduceat(np.add.reduceat(g.astype(np.float64), ys, axis=0), xs, axis=1)
  cnt = np.outer(np.diff(np.r_[ys, g.shape[0]]), np.diff(np.r_[xs, g.shape[1]]))
  return s / cnt


def nd_test(mi, mj, ti=None, tj=None):
  """Rules (a)-(c) for one pair (the name rule (d) is applied by the caller). Returns list of (rule, value)."""
  A, B = mi['grid'], mj['grid']
  if mi['gsha'] == mj['gsha']:
    return [('a_identical', 1.0)]
  out = []
  if A.shape != B.shape:
    ra, rb = A.shape[0] / A.shape[1], B.shape[0] / B.shape[1]
    if abs(ra / rb - 1) <= 0.10:
      ta = thumb(A) if ti is None else ti; tb = thumb(B) if tj is None else tj
      if ta.std() > 0 and tb.std() > 0:
        r = float(np.corrcoef(ta.ravel(), tb.ravel())[0, 1])
        if r >= PEARSON_THUMB:
          out.append(('c_thumbnail_pearson', r))
  small, big = (A, B) if A.size <= B.size else (B, A)
  if small.shape[0] <= big.shape[0] and small.shape[1] <= big.shape[1]:
    k, po = containment(small, big)
    synth = mi['file'].split('/')[0] in SYNTH_FOLDERS and mj['file'].split('/')[0] in SYNTH_FOLDERS
    if synth and 1 - po <= MAX_DISAGREE_SYNTH:
      out.append(('b_containment_disagreement', 1 - po))
    elif not synth and k >= KAPPA:
      out.append(('b_containment_kappa', k))
  return out


def stem(name):
  toks = os.path.splitext(name)[0].split('_')
  return [t for t in toks if t not in VARIANT_TOKENS]


def name_same(n1, n2):
  s1, s2 = stem(n1), stem(n2)
  if min(len(s1), len(s2)) < 2 or s1[0] != s2[0]:
    return False
  a, b = '_'.join(s1), '_'.join(s2)
  return a.startswith(b) or b.startswith(a)


class UF:
  def __init__(self, n):
    self.p = list(range(n))

  def f(self, i):
    while self.p[i] != i:
      self.p[i] = self.p[self.p[i]]; i = self.p[i]
    return i

  def u(self, i, j):
    self.p[self.f(i)] = self.f(j)


_W = {}


def _init_nd(a, ta, b, tb):
  _W.update(a=a, ta=ta, b=b, tb=tb)


def _nd_job(ij):
  i, j = ij
  return i, j, nd_test(_W['a'][i], _W['b'][j], _W['ta'][i], _W['tb'][j])


def nd_parallel(a, b, pairs, workers=7):
  """nd_test over index pairs (i in a, j in b) on a process pool; deterministic, order-independent."""
  from multiprocessing import Pool
  ta = [thumb(m['grid']) for m in a]; tb = ta if b is a else [thumb(m['grid']) for m in b]
  with Pool(workers, initializer=_init_nd, initargs=(a, ta, b, tb)) as pool:
    res = pool.map(_nd_job, pairs, chunksize=64)
  return sorted(res)


def nd_pairs(maps, same_family_names=True):
  """maps: list of dict(file, family, grid, gsha). Returns list of (i, j, rule, value) near-duplicate edges."""
  edges = []
  pairs = list(itertools.combinations(range(len(maps)), 2))
  for i, j in pairs:
    if same_family_names and maps[i]['family'] == maps[j]['family'] and name_same(maps[i]['name'], maps[j]['name']):
      edges.append((i, j, 'd_name', 1.0))
  for i, j, hits in nd_parallel(maps, maps, pairs):
    for rule, v in hits:
      edges.append((i, j, rule, v))
  return edges


def eligible(path, grid, gsha):
  h, w = grid.shape
  if h < 200 or w < 200:
    return False, f'too small {h}x{w}'
  for s, b in itertools.product(SIZES, BLOCKAGES):
    sc = scenarios_v2.build('file', s, 0.0, b, scen_seed(gsha, s), map_file=path)
    if sc is None:
      return False, f'build failed size={s} blockage={b}'
    gm = sc[0]
    if gm.width != s or gm.height != s:
      return False, f'crop shape {gm.width}x{gm.height} at size={s}'
    if len(largest_component(gm)) < 0.3 * s * s:
      return False, f'crop free component < 0.3 at size={s} blockage={b}'
  return True, 'ok'


def load_pool():
  inv = json.load(open(os.path.join(OUT, 'e1_inventory_full.json'), encoding='utf-8'))
  used = {r['file'] for r in inv['files'] if r['used']}
  pool = []
  for r in inv['files']:
    p = os.path.join(MAPDIR, r['file'])
    g = load_map(p).grid.astype(bool)
    fam = r['folder']
    for k, (sub, pre) in P_SETS.items():
      if r['folder'] == sub and os.path.basename(r['file']).startswith(pre):
        fam = k
    pool.append(dict(file=r['file'], name=os.path.basename(r['file']), family=fam, grid=g, gsha=r['sha256_grid'],
                     fsha=r['sha256_file'], used=r['file'] in used, path=p))
  return pool, inv


def main():
  os.makedirs(OUT, exist_ok=True)
  pool, inv = load_pool()
  cand_fams = list(P_SETS) + N_FAMS + ([N_FALLBACK] if any(m['family'] == N_FALLBACK for m in pool) else [])
  cand = [m for m in pool if m['family'] in cand_fams or m['file'] in S_FILES]
  prior = [m for m in pool if m['used']]
  # ND within candidates (all families together: cross-family duplicates are caught too)
  big = [i for i, m in enumerate(cand) if min(m['grid'].shape) >= 200]
  sub_edges = nd_pairs([cand[i] for i in big])
  edges = [(big[i], big[j], r, v) for i, j, r, v in sub_edges]
  print(f'candidate ND done: {len(edges)} edges among {len(big)} files', flush=True)
  uf = UF(len(cand))
  for i, j, _, _ in edges:
    uf.u(i, j)
  # ND against every previously used map (thumbnail + containment + identity; names differ across families)
  prior_hits = {}
  bigc = [cand[i] for i in big]
  for k, q, hits in nd_parallel(bigc, prior, [(k, q) for k in range(len(bigc)) for q in range(len(prior))]):
    for rule, v in hits:
      prior_hits.setdefault(big[k], []).append([prior[q]['file'], rule, v])
  print(f'prior check done: {len(prior_hits)} candidates match a used map', flush=True)
  # eligibility of every candidate file
  rows = []
  print(f'ND done: {len(edges)} edges; eligibility of {len(cand)} files on 7 workers', flush=True)
  from multiprocessing import Pool
  with Pool(7) as pool:
    elig = pool.starmap(eligible, [(m['path'], m['grid'], m['gsha']) for m in cand], chunksize=1)
  for i, m in enumerate(cand):
    ok, why = elig[i]
    if i in prior_hits:
      ok, why = False, 'near-duplicate of a previously used map'
    rows.append(dict(file=m['file'], family=m['family'], shape=f"{m['grid'].shape[0]}x{m['grid'].shape[1]}",
                     sha256_file=m['fsha'], sha256_grid=m['gsha'], cluster=uf.f(i), eligible=ok, reason=why,
                     prior_nd=json.dumps(prior_hits.get(i, []))))
    print(f'{i + 1}/{len(cand)} {m["file"]} {why}', flush=True)
  aud = pd.DataFrame(rows)
  # cluster ids readable: family + smallest grid sha in the cluster
  cid = aud.groupby('cluster')['sha256_grid'].transform('min').str[:12]
  aud['cluster_id'] = aud['family'] + ':' + cid
  fam_of_cluster = aud.groupby('cluster')['family'].nunique()
  aud['cluster_spans_families'] = aud['cluster'].map(fam_of_cluster) > 1
  # selection
  sel = {}
  for fam in cand_fams + ['S']:
    sub = aud[aud['file'].isin(S_FILES)] if fam == 'S' else aud[(aud['family'] == fam) & ~aud['file'].isin(S_FILES)]
    el = sub[sub['eligible']]
    reps = el.sort_values('sha256_grid').groupby('cluster').head(1).sort_values('sha256_grid')
    k = {'S': 2}.get(fam, 10 if fam in P_SETS else N_PER_FAMILY)
    sel[fam] = dict(files_total=int(len(sub)), clusters_total=int(sub['cluster'].nunique()),
                    eligible_files=int(len(el)), eligible_clusters=int(el['cluster'].nunique()),
                    selected=reps.head(k)['file'].tolist(),
                    # P: every eligible cluster is taken (no replacement files exist); a shortfall is reported
                    enough=bool(len(reps) >= k) if fam not in P_SETS else bool(len(reps) > 0),
                    shortfall=int(max(0, k - len(reps))))
  aud['selected'] = aud['file'].isin([f for v in sel.values() for f in v['selected']])
  aud.drop(columns=['cluster']).to_csv(os.path.join(OUT, 'e1_map_audit.csv'), index=False)
  da2_ok = sel['da2']['enough']
  n_fams = N_FAMS if da2_ok else [f for f in N_FAMS if f != 'da2'] + [N_FALLBACK]
  if not da2_ok and N_FALLBACK not in sel:
    print('da2 has fewer than 20 eligible independent sources: dao is needed (D-2). Manifest NOT written.')
    json.dump(dict(selection=sel, edges=len(edges)), open(os.path.join(OUT, 'e1_selection_interim.json'), 'w'), indent=1)
    return 2
  # episodes
  eps = []
  for mt, size, dens, sd in itertools.product(['random', 'rooms'], SIZES, DENSITIES, G_SEEDS):
    for R, bl in itertools.product(RADII, BLOCKAGES):
      eps.append(dict(group='G', family=mt, map_type=mt, map_file='', source_id=f'{mt}|{size}|{dens}|{sd}',
                      size=size, density=dens, seed=sd, R=R, blockage=bl))
  amap = aud.set_index('file')
  for grp, fams in [('P', list(P_SETS)), ('N', n_fams), ('S', ['S'])]:
    for fam in fams:
      for f in sel[fam]['selected']:
        r = amap.loc[f]
        for size in SIZES:
          for R, bl in itertools.product(RADII, BLOCKAGES):
            eps.append(dict(group=grp, family=(r['family'] if grp != 'S' else 'street256_unused'),
                            map_type=(r['family'] if grp != 'S' else 'street256_unused'), map_file=f,
                            source_id=r['cluster_id'], size=size, density=0.0,
                            seed=scen_seed(r['sha256_grid'], size), R=R, blockage=bl))
  E = pd.DataFrame(eps)
  E['split'] = 'external'
  E['map_sha256_grid'] = E['map_file'].map(lambda f: amap.loc[f, 'sha256_grid'] if f else '')
  E['episode_key'] = (E['group'] + '|' + E['family'] + '|' + E['map_sha256_grid'].str[:16] + '|' + E['size'].astype(str)
                      + '|' + E['density'].astype(str) + '|' + E['seed'].astype(str) + '|' + E['R'].astype(str) + '|'
                      + E['blockage'])
  assert E['episode_key'].is_unique
  # GE1 checks
  used_seeds = {k: set(v) for k, v in inv['seeds_used_by_map_type'].items()}
  all_used_seeds = set().union(*used_seeds.values())
  ge1 = dict(
    unreadable_files=len(inv['unreadable']),
    selected_name_or_content_match_with_used=int(aud[aud['selected'] & (aud['prior_nd'] != '[]')].shape[0]),
    selected_clusters_spanning_families=int(aud[aud['selected'] & aud['cluster_spans_families']].shape[0]),
    g_seeds_in_any_used_seed_list=sorted(set(G_SEEDS) & all_used_seeds),
    scenario_seeds_in_used_seed_lists=sorted(set(E.loc[E['group'] != 'G', 'seed']) & all_used_seeds),
    duplicate_selected_grids=int(aud[aud['selected']].duplicated('sha256_grid').sum()),
    one_source_per_cluster=bool(aud[aud['selected'] & (aud['family'] != 'street')].groupby('cluster_id').size().max() == 1),
    enough_sources={k: v['enough'] for k, v in sel.items() if k in n_fams + ['S']},
    p_sources_by_setting={k: len(sel[k]['selected']) for k in P_SETS},
    p_shortfall_by_setting={k: sel[k]['shortfall'] for k in P_SETS},
    all_candidate_files_checked=bool(len(aud) == len(cand)))
  ge1['pass'] = bool(ge1['unreadable_files'] == 0 and ge1['selected_name_or_content_match_with_used'] == 0
                     and not ge1['g_seeds_in_any_used_seed_list'] and not ge1['scenario_seeds_in_used_seed_lists']
                     and ge1['duplicate_selected_grids'] == 0 and ge1['one_source_per_cluster']
                     and ge1['selected_clusters_spanning_families'] == 0 and all(ge1['enough_sources'].values())
                     and ge1['all_candidate_files_checked'] and sum(ge1['p_sources_by_setting'].values()) > 0)
  E.to_csv(os.path.join(OUT, 'e1_manifest_episodes.csv'), index=False)
  counts = E.groupby('group').agg(episodes=('episode_key', 'size'), sources=('source_id', 'nunique')).to_dict(orient='index')
  man = dict(
    version=1, created_note='deterministic from map geometry and file hashes only; no policy output used',
    rules=__doc__, kappa_threshold=KAPPA, g_seeds=G_SEEDS, n_families=n_fams, p_sets=list(P_SETS), s_files=S_FILES,
    selection=sel, nd_edges=[[cand[i]['file'], cand[j]['file'], r, round(v, 4)] for i, j, r, v in edges],
    counts=counts, n_episodes=int(len(E)), ge1=ge1,
    archives=json.load(open(os.path.join(BASE, 'results', 'v3_cplus_prep', 'extract_log.json'))),
    episodes_csv_sha256=file_sha(os.path.join(OUT, 'e1_manifest_episodes.csv')),
    map_audit_csv_sha256=file_sha(os.path.join(OUT, 'e1_map_audit.csv')))
  with open(os.path.join(OUT, 'e1_manifest.json'), 'w', encoding='utf-8') as f:
    json.dump(man, f, indent=1)
  print(json.dumps(dict(counts=counts, n=len(E), ge1=ge1,
                        selection={k: {x: y for x, y in v.items() if x != 'selected'} for k, v in sel.items()}), indent=1))
  return 0 if ge1['pass'] else 1


if __name__ == '__main__':
  sys.exit(main())
