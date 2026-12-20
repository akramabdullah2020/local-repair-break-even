"""Read-only re-check of v3 confidence intervals under three cluster definitions (existing v3 data only).
  A  B-Audit definition: generated families -> one cluster per episode (8,119 clusters), unstratified
  B  corrected origin (generated map = type|size|density|seed; Moving AI = file), unstratified
  C  corrected origin, stratified by family (the C+ definition used for E1; = results/cplus/dryrun_v3)
Percentile CIs, B = 10,000. Writes results/cplus/v3_ci_recheck.json."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyze_cplus as A  # noqa: E402

B = 10_000
ch = json.load(open('results/cplus/choices_e2.json', encoding='utf-8'))
ep, _ = A.load_paired('results/v3_events/full_eval', ch, v3=True)
E = ep[ep['n_events'] > 0].copy()
gen = E['map_type'].isin(['random', 'rooms'])
E['cl_A'] = np.where(gen, E.index.astype(str), E['map_type'] + '/' + E['map_name'].astype(str))
E['cl_B'] = A.origin(E)


def boot(df, num, den, cl, strat, seed):
  cs = df.groupby((['family'] if strat else []) + [cl])[[num, den]].sum().reset_index()
  rng = np.random.default_rng(seed); Nm = np.zeros(B); Dn = np.zeros(B)
  groups = cs.groupby('family') if strat else [(None, cs)]
  for _, g in groups:
    a, d = g[num].values.astype(float), g[den].values.astype(float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    Nm += a[idx].sum(1); Dn += d[idx].sum(1)
  r = Nm / Dn
  return float(cs[num].sum() / cs[den].sum()), [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], int(len(cs))


cov6 = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= 64)]
tests = {'H1_OCU/ARU': (E, 'OCU_DSTAR', 'ARU_DSTAR', True), 'H2_EOU/ARU_cov6': (cov6, 'EOU_total_edges', 'ARU_DSTAR', True),
         'H4_K16/G': (E, 'K16_DSTAR', 'G_DSTAR', False), 'H4_K16/AR': (E, 'K16_DSTAR', 'AR_DSTAR', False),
         'H5_A/G': (E, 'A_DSTAR', 'G_DSTAR', False), 'H5_A/AR': (E, 'A_DSTAR', 'AR_DSTAR', False)}
out = dict(note=__doc__, episodes=int(len(E)), clusters=dict(A=int(E['cl_A'].nunique()), B=int(E['cl_B'].nunique())), tests={})
for i, (k, (d, n, dn, gap)) in enumerate(tests.items()):
  row = {}
  for j, (lab, cl, st) in enumerate([('A_bAudit', 'cl_A', False), ('B_origin_unstrat', 'cl_B', False), ('C_origin_strat', 'cl_B', True)]):
    p, c, nc = boot(d, n, dn, cl, st, 2026122100 + 10 * i + j)
    row[lab] = dict(point=(1 - p) if gap else p, ci95=([1 - c[1], 1 - c[0]] if gap else c), clusters=nc)
  out['tests'][k] = row
json.dump(out, open('results/cplus/v3_ci_recheck.json', 'w', encoding='utf-8'), indent=1)
for k, v in out['tests'].items():
  print(k, {l: (round(x['point'], 4), [round(c, 4) for c in x['ci95']], x['clusters']) for l, x in v.items()})
