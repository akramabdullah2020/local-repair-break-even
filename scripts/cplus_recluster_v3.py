"""C+ prep (decisions §1): re-assess v3 cluster-bootstrap CIs with the corrected generated-map cluster.
Generated maps are shared by all R and blockage variants of one (map_type, size, density, seed)
(scripts/cplus_check_generated_clusters.py), so the generated 'source' cluster is that 4-tuple,
not the episode. Moving AI stays clustered by source map file. Reads frozen v3 outputs only."""
import json, os, sys
import numpy as np, pandas as pd
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
from analyze_v3 import v3_policy_costs, episode_table, EP, CELL
from review_analyses import boot_ratio, source_cluster, GENERATED
import phase_cplus_checks as pc

def origin_cluster(df):
  gen = df['map_type'].isin(GENERATED)
  g = df['map_type'] + '|' + df['size'].astype(str) + '|' + df['density'].astype(str) + '|' + df['seed'].astype(str)
  return np.where(gen, g, df['map_type'] + '/' + df['map_name'].astype(str))

def ci(num, den, cl, seed=1):
  r = boot_ratio(num, den, cl, seed=seed); return dict(ratio=r['ratio'], ci=[r['ci_low'], r['ci_high']], n=r['n_clusters'])

ev = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'events.csv'))
tr = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_train', 'events.csv'))
eps = pd.read_csv(os.path.join(BASE, 'results', 'v3_events', 'full_eval', 'episodes.csv'))
c = v3_policy_costs(ev); ep = episode_table(ev, c)
tmp = {}
pc.mf_rule(tr, ev, ep, 'B', 'a', tmp); pc.mf_rule(tr, ev, ep, 'B', 'b', tmp, keys=['map_type', 'size', 'R'], name='MFBOBS_DSTAR')
old, new = source_cluster(ep), origin_cluster(ep)
out = {'n_clusters_old': int(pd.Series(old).nunique()), 'n_clusters_new': int(pd.Series(new).nunique())}
pairs = {'OCU/ARU': ('OCU_DSTAR', 'ARU_DSTAR'), 'ARU/G_DSTAR': ('ARU_DSTAR', 'G_DSTAR'),
         'PRED/G_DSTAR': ('PRED_DSTAR', 'G_DSTAR'), 'MFB/PRED': ('MFB_DSTAR', 'PRED_DSTAR'),
         'MFOBS/PRED': ('MFBOBS_DSTAR', 'PRED_DSTAR'), 'MFOBS/G_DSTAR': ('MFBOBS_DSTAR', 'G_DSTAR')}
for k, (a, b) in pairs.items():
  out[k] = dict(old=ci(ep[a], ep[b], old), new=ci(ep[a], ep[b], new))
# generated-only subset (where the change matters)
g = ep[ep['map_type'].isin(GENERATED)]
out['generated_only_OCU/ARU'] = dict(old=ci(g['OCU_DSTAR'], g['ARU_DSTAR'], source_cluster(g)),
                                     new=ci(g['OCU_DSTAR'], g['ARU_DSTAR'], origin_cluster(g)))
# E8 on covered
E = eps.merge(ep[EP + ['ARU_DSTAR', 'OCU_DSTAR', 'map_name']], on=EP, how='inner', suffixes=('_x', ''))
cov = E[(E['n_events'] > 0) & (E['EOU_covered'] == 1)]
d = cov['OCU_DSTAR'] - cov['EOU_total_edges']
out['E8_delta_future'] = dict(old=ci(d, cov['ARU_DSTAR'], source_cluster(cov)), new=ci(d, cov['ARU_DSTAR'], origin_cluster(cov)))
out['EOU_covered_saving_EOU/ARU'] = dict(old=ci(cov['EOU_total_edges'], cov['ARU_DSTAR'], source_cluster(cov)),
                                         new=ci(cov['EOU_total_edges'], cov['ARU_DSTAR'], origin_cluster(cov)))
# precision of the generated-family gap per origin cluster (for E1 G planning)
gg = g.assign(cl=origin_cluster(g)).groupby('cl')[['OCU_DSTAR', 'ARU_DSTAR']].sum()
gap = 1 - gg['OCU_DSTAR'] / gg['ARU_DSTAR']
out['generated_origin_clusters'] = dict(n=int(len(gg)), episodes_per_cluster=float(len(g) / len(gg)), sd_gap=float(gap.std()))
rng = np.random.default_rng(7); prec = {}
for n in [40, 80, 160, 320]:
  w = []
  for _ in range(400):
    sub = gg.iloc[rng.choice(len(gg), n, replace=True)]
    r = boot_ratio(sub['OCU_DSTAR'].values, sub['ARU_DSTAR'].values, np.arange(n), n_boot=500, seed=int(rng.integers(1e9)))
    w.append((r['ci_high'] - r['ci_low']) / 2)
  prec[n] = float(np.median(w))
out['generated_gap_halfwidth_by_origin_clusters'] = prec
json.dump(out, open(os.path.join(BASE, 'results', 'v3_cplus_prep', 'recluster_v3.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items()}, indent=0)[:3000])
