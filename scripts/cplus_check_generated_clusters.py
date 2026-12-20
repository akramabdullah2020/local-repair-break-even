"""C+ prep check (decisions §1): is the generated base map shared across R and blockage for one
(map_type, size, density, seed)? build() takes no R argument, so R-variants are identical by
construction; this script checks blockage variants by hashing the grid and start/goal."""
import hashlib, itertools, json, os, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, BASE)
from src import scenarios_v2
from run_events import SIZES, DENSITIES, BLOCKAGES, GENERATED

def h(gm):
  return hashlib.sha256(gm.grid.astype('int8').tobytes() + str(gm.grid.shape).encode()).hexdigest()[:16]

seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
rows = []
for mt, size, dens, sd in itertools.product(GENERATED, SIZES, DENSITIES, seeds):
  hs, sg = set(), set()
  for bl in BLOCKAGES:
    sc = scenarios_v2.build(mt, size, dens, bl, sd)
    if sc is None:
      continue
    gm, s, g, ev, info = sc
    hs.add(h(gm)); sg.add((s, g))
  rows.append(dict(map_type=mt, size=size, density=dens, seed=sd, n_grids=len(hs), n_startgoal=len(sg)))
same_grid = sum(r['n_grids'] == 1 for r in rows); same_sg = sum(r['n_startgoal'] == 1 for r in rows)
out = dict(seeds=seeds, n_groups=len(rows), groups_one_grid_across_blockages=same_grid,
           groups_one_start_goal=same_sg, r_in_build_signature=False, rows=rows)
p = os.path.join(BASE, 'results', 'v3_cplus_prep', 'generated_cluster_check.json')
json.dump(out, open(p, 'w', encoding='utf-8'), indent=1)
print(len(rows), same_grid, same_sg)
