"""Phase C+ analysis (docs/Phase_CPlus_Experimental_Protocol.md, sections 5-7). Frozen by SHA-256 before E1.

  python analyze_cplus.py --events results/cplus/e1_events --closed results/cplus/e1_closed_loop \
      --v3-events results/v3_events/full_eval --out results/cplus/e1_analysis            # E1 (after approval)
  python analyze_cplus.py --dry-run-v3 --out results/cplus/dryrun_v3                    # dry run on v3

Groups are analysed separately (G, P, N; S descriptive). Inference: ratio of sums, cluster bootstrap stratified by
family (clusters: G origin = map_type|size|density|seed; P/N/S source; v3 dry run: corrected origin clusters).
Families of tests (Holm): F1 = H9 (G, P, N), p = max(p_paired, p_closed); F2 = H8 (G, P, N); F3 = paired secondary
(H4-E, H5-E); F4 = closed-loop secondary (same contrasts). H1-E, H2-E, H9b and descriptive outputs are not corrected.
Every join is logged (rows before / after); any loss or duplication stops the analysis.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
from analyze_v3 import v3_policy_costs, episode_table, EP  # noqa: E402
from src.mf_rules import decide  # noqa: E402

GENERATED = ['random', 'rooms']
B_TEST, B_DESC = 10_000, 2_000
SEED = dict(h9_paired=2026121901, h9_closed=2026121902, h8=2026121903, desc=2026121910, v3diff=2026121920,
            f3=2026121930, f4=2026121940, tau=2026121950)
GROUP_IDX = {'G': 0, 'P': 10, 'N': 20, 'S': 30, 'V3': 40}
MARGIN_H9, MARGIN_H8 = 0.99, 0.01
SENS = [0.005, 0.02]
OPERATIONAL_PAIRED = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR',
                      'K16_DSTAR', 'A_DSTAR', 'MF_OBS_DSTAR']
CL_NAME = {'K16_DSTAR': 'K_DSTAR'}
SECONDARY = [('K16_DSTAR', 'G_DSTAR'), ('K16_DSTAR', 'AR_DSTAR'), ('A_DSTAR', 'G_DSTAR'), ('A_DSTAR', 'AR_DSTAR')]
LOG = []


def log_join(name, before, after, expect_equal=True):
  LOG.append(dict(join=name, rows_before=int(before), rows_after=int(after)))
  if expect_equal and before != after:
    raise SystemExit(f'join {name}: {before} -> {after} rows (loss or duplication); analysis stopped')


def origin(df):
  gen = df['map_type'].isin(GENERATED)
  g = df['map_type'] + '|' + df['size'].astype(str) + '|' + df['density'].astype(str) + '|' + df['seed'].astype(str)
  return np.where(gen, g, df['map_type'] + '/' + df['map_name'].astype(str))


# ----------------------------------------------------------------------------- bootstrap
def cluster_sums(df, cols):
  return df.groupby(['family', 'cluster'])[cols].sum().reset_index()


def boot(cs, num, den, B, seed):
  """Stratified (family) cluster bootstrap of sum(num)/sum(den); cs = cluster sums. Returns point, draws."""
  rng = np.random.default_rng(seed)
  A = np.zeros(B); D = np.zeros(B)
  for _, g in cs.groupby('family'):
    a, d = g[num].values.astype(float), g[den].values.astype(float)
    idx = rng.integers(0, len(a), size=(B, len(a)))
    A += a[idx].sum(1); D += d[idx].sum(1)
  return float(cs[num].sum() / cs[den].sum()), A / D


def p_upper(draws, margin):
  """H0: theta >= margin vs H1: theta < margin. p = (1 + #{theta* >= margin}) / (B + 1)."""
  return float((1 + np.sum(draws >= margin)) / (len(draws) + 1))


def holm(p):
  p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.0
  for i, k in enumerate(o):
    run = max(run, min(1.0, (m - i) * p[k])); adj[k] = run
  return adj


def ci(draws, lo=2.5, hi=97.5):
  return [float(np.percentile(draws, lo)), float(np.percentile(draws, hi))]


# ----------------------------------------------------------------------------- data
def add_mf(ep, ch):
  for name, col in [('MF_OBS_DSTAR', 'MF_OBS_DSTAR'), ('MF_OBS_FAM_DSTAR', 'MF_OBS_FAM_DSTAR'), ('MF_CELL_DSTAR', 'MF_CELL_DSTAR')]:
    allowed = {'MF_OBS_DSTAR': ['size', 'R'], 'MF_OBS_FAM_DSTAR': ['size', 'R', 'family'],
               'MF_CELL_DSTAR': ['size', 'R', 'map_type', 'blockage']}[name]
    rep = np.array([decide(ch, name, {k: (int(r[k]) if k in ('size', 'R') else r[k]) for k in allowed})
                    for r in ep[allowed].to_dict(orient='records')])
    ep[col] = np.where(rep, ep['AR_DSTAR'], ep['G_DSTAR'])
    ep[col + '_attempt'] = rep.astype(int)
  return ep


def load_paired(d, ch, v3=False):
  ev = pd.read_csv(os.path.join(d, 'events.csv'), keep_default_na=True, low_memory=False)
  eps = pd.read_csv(os.path.join(d, 'episodes.csv'), low_memory=False)
  eps = eps[eps['built'] == 1]
  n_ep = len(eps.drop_duplicates(EP))
  if n_ep != len(eps):
    raise SystemExit('episode key EP is not unique in episodes.csv')
  if v3:
    for t in (ev, eps):
      t['group'] = 'V3'; t['family'] = t['map_type']
  else:
    # cell constancy by an independent id (episode_key): one size/R/blockage/family per key
    span = ev.groupby('episode_key')[['size', 'R', 'blockage', 'family', 'map_type']].nunique().max().max()
    if span != 1:
      raise SystemExit('an episode key spans several cells')
    if not (eps['split'] == 'external').all():
      raise SystemExit("E1 rows must carry split = 'external'")
  c = v3_policy_costs(ev); ep = episode_table(ev, c)
  meta_cols = ['group', 'family'] + (['episode_key', 'source_id'] if not v3 else [])
  first = ev.groupby(EP)[meta_cols].first().reset_index()
  b = len(ep); ep = ep.merge(first, on=EP, how='left'); log_join('episodes+meta', b, len(ep))
  b = len(ep)
  ep = ep.merge(eps[EP + ['n_events', 'EOU_total_edges', 'EOU_branches', 'EOU_covered', 'success', 'collision']],
                on=EP, how='inner', suffixes=('', '_ep'))
  log_join('event-episodes x episodes.csv', b, len(ep))
  ep['cluster'] = origin(ep) if v3 else np.where(ep['group'] == 'G', ep['source_id'], ep['source_id'].astype(str))
  ep = add_mf(ep, ch)
  return ep, eps


def load_closed(d, v3=False):
  cl = pd.read_csv(os.path.join(d, 'episodes.csv'), low_memory=False)
  cl = cl[cl['built'] == 1]
  if 'rep' in cl:
    cl = cl[cl['rep'] == 0]
  if v3:
    cl['group'] = 'V3'; cl['family'] = cl['map_type']
  return cl


# ----------------------------------------------------------------------------- analyses
def h9(ep_g, cl_g, gname, ch):
  gi = GROUP_IDX[gname]
  cs = cluster_sums(ep_g, ['PRED_DSTAR', 'MF_OBS_DSTAR'])
  r_p, d_p = boot(cs, 'PRED_DSTAR', 'MF_OBS_DSTAR', B_TEST, SEED['h9_paired'] + gi)
  out = dict(paired=dict(ratio=r_p, ci95=ci(d_p), upper95=float(np.percentile(d_p, 95)), p=p_upper(d_p, MARGIN_H9),
                         n_clusters=int(len(cs)), n_episodes=int(len(ep_g))))
  if cl_g is not None and len(cl_g):
    w = cl_g.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first')
    need = ['PRED_DSTAR', 'MF_OBS_DSTAR']
    if all(p in w for p in need):
      w = w[need].dropna().reset_index()
      keyc = ep_g[EP + ['family', 'cluster']]
      b = len(w); w = w.merge(keyc, on=EP, how='inner'); log_join(f'closed x paired keys {gname}', b, len(w))
      cs2 = cluster_sums(w, need)
      r_c, d_c = boot(cs2, 'PRED_DSTAR', 'MF_OBS_DSTAR', B_TEST, SEED['h9_closed'] + gi)
      out['closed'] = dict(ratio=r_c, ci95=ci(d_c), upper95=float(np.percentile(d_c, 95)), p=p_upper(d_c, MARGIN_H9),
                           n_clusters=int(len(cs2)), n_episodes=int(len(w)))
      for m in SENS:
        out[f'sensitivity_margin_{m}'] = dict(paired_p=p_upper(d_p, 1 - m), closed_p=p_upper(d_c, 1 - m))
  out['p_group'] = max(out['paired']['p'], out.get('closed', {}).get('p', 1.0))
  out['closed_available'] = 'closed' in out
  out['worse_descriptive'] = bool(out['paired']['ci95'][0] > 1.01 and out.get('closed', {}).get('ci95', [0])[0] > 1.01)
  return out


def h8(ep_g, gname, cap):
  gi = GROUP_IDX[gname]
  E = ep_g[ep_g['n_events'] > 0].copy()
  cov = E[E['EOU_covered'] == 1].copy()
  res = {}
  for lab, sub in [('cap_run', cov), ('cap6_subset', cov[cov['EOU_branches'] <= 64])]:
    if not len(sub):
      res[lab] = None; continue
    sub = sub.assign(d=sub['OCU_DSTAR'] - sub['EOU_total_edges'])
    viol = int((sub['d'] < -1e-9).sum())
    if viol:
      raise SystemExit(f'G4 violated in {gname}: EOU > OCU in {viol} episodes (bug); analysis stopped')
    cs = cluster_sums(sub, ['d', 'ARU_DSTAR'])
    r, dr = boot(cs, 'd', 'ARU_DSTAR', B_TEST, SEED['h8'] + gi + (0 if lab == 'cap_run' else 5))
    pos = sub[sub['d'] > 1e-9]
    top = sub.nlargest(10, 'd')
    res[lab] = dict(delta=r, upper95=float(np.percentile(dr, 95)), ci90=ci(dr, 5, 95), p=p_upper(dr, MARGIN_H8),
                    sens_p={str(m): p_upper(dr, m) for m in SENS},
                    episodes=int(len(sub)), episodes_delta_pos=int(len(pos)),
                    clusters=int(len(cs)), clusters_delta_pos=int((cs['d'] > 1e-9).sum()),
                    top10_share=float(top['d'].sum() / sub['d'].sum()) if sub['d'].sum() > 0 else None)
  unc = E[E['EOU_covered'] != 1]
  res['coverage'] = dict(
    episodes_with_events=int(len(E)), covered=int(len(cov)), covered_share_episodes=float(len(cov) / max(len(E), 1)),
    covered_share_ARU_cost=float(cov['ARU_DSTAR'].sum() / max(E['ARU_DSTAR'].sum(), 1)),
    uncovered=int(len(unc)), uncovered_share_ARU_cost=float(unc['ARU_DSTAR'].sum() / max(E['ARU_DSTAR'].sum(), 1)),
    bounds_full_sample=dict(
      EOU_saving_lower=1 - (cov['EOU_total_edges'].sum() + unc['OCU_DSTAR'].sum()) / max(E['ARU_DSTAR'].sum(), 1),
      EOU_saving_upper=1 - cov['EOU_total_edges'].sum() / max(E['ARU_DSTAR'].sum(), 1),
      note='uncovered EOU in [0, OCU]; H8 is not generalised to uncovered episodes'))
  return res


def gaps(ep_g, gname, v3_ep=None):
  gi = GROUP_IDX[gname]
  E = ep_g[ep_g['n_events'] > 0]
  cs = cluster_sums(E, ['OCU_DSTAR', 'ARU_DSTAR'])
  r, dr = boot(cs, 'OCU_DSTAR', 'ARU_DSTAR', B_DESC, SEED['desc'] + gi)
  out = dict(H1E=dict(g1=1 - r, ci95=[1 - ci(dr)[1], 1 - ci(dr)[0]], denominator='sum ARU_DSTAR', clusters=int(len(cs))))
  cov6 = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= 64)]
  if len(cov6):
    cs2 = cluster_sums(cov6, ['EOU_total_edges', 'ARU_DSTAR'])
    r2, d2 = boot(cs2, 'EOU_total_edges', 'ARU_DSTAR', B_DESC, SEED['desc'] + gi + 1)
    out['H2E_cap6'] = dict(g2=1 - r2, ci95=[1 - ci(d2)[1], 1 - ci(d2)[0]], episodes=int(len(cov6)))
  cov = E[E['EOU_covered'] == 1]
  if len(cov) != len(cov6):
    cs3 = cluster_sums(cov, ['EOU_total_edges', 'ARU_DSTAR'])
    r3, d3 = boot(cs3, 'EOU_total_edges', 'ARU_DSTAR', B_DESC, SEED['desc'] + gi + 2)
    out['H2E_cap_run'] = dict(g2=1 - r3, ci95=[1 - ci(d3)[1], 1 - ci(d3)[0]], episodes=int(len(cov)))
  if v3_ep is not None:
    V = v3_ep[v3_ep['n_events'] > 0]
    vs = cluster_sums(V, ['OCU_DSTAR', 'ARU_DSTAR'])
    rv, dv = boot(vs, 'OCU_DSTAR', 'ARU_DSTAR', B_DESC, SEED['v3diff'] + gi)
    # independent resampling of the two sets: E1 draws dr (same B) vs v3 draws dv
    diff = (1 - dr) - (1 - dv)
    out['H1E_minus_v3'] = dict(value=(1 - r) - (1 - rv), ci95=ci(diff), g1_v3=1 - rv,
                              note='independent bootstrap of the two sets, pairing kept within each; overlap of '
                                   'intervals is not a replication criterion')
    out['composition'] = dict(
      e1_families=E.groupby('family').size().to_dict(), v3_families=V.groupby('map_type').size().to_dict())
  return out


def secondary(ep_g, cl_g, gname):
  gi = GROUP_IDX[gname]; rows = []
  for k, (a, b) in enumerate(SECONDARY):
    cs = cluster_sums(ep_g, [a, b])
    r, d = boot(cs, a, b, B_TEST, SEED['f3'] + gi + k)
    rows.append(dict(family='F3', group=gname, test=f'{a}/{b}', ratio=r, ci95=ci(d), p=p_upper(d, 1.0)))
    if cl_g is not None and len(cl_g):
      ca, cb = CL_NAME.get(a, a), CL_NAME.get(b, b)
      w = cl_g.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first')
      if ca in w and cb in w:
        w = w[[ca, cb]].dropna().reset_index().merge(ep_g[EP + ['family', 'cluster']], on=EP, how='inner')
        cs2 = cluster_sums(w, [ca, cb])
        r2, d2 = boot(cs2, ca, cb, B_TEST, SEED['f4'] + gi + k)
        rows.append(dict(family='F4', group=gname, test=f'{ca}/{cb} (closed loop)', ratio=r2, ci95=ci(d2), p=p_upper(d2, 1.0)))
  return rows


def reporting(ep_g, cl_g):
  pols = [p for p in OPERATIONAL_PAIRED + ['MF_OBS_FAM_DSTAR', 'MF_CELL_DSTAR', 'ORACLE_DSTAR', 'ORACLE_U_DSTAR',
                                            'OCU_DSTAR'] if p in ep_g]
  paired = {p: float(ep_g[p].sum() / ep_g['G_DSTAR'].sum()) for p in pols}
  out = dict(paired_ratio_vs_G_DSTAR=paired)
  if cl_g is not None and len(cl_g):
    t = cl_g.groupby('policy').agg(episodes=('success', 'size'), success=('success', 'mean'), collisions=('collision', 'sum'),
                                   incomplete=('incomplete', 'sum'), edges=('total_edges', 'sum'), path_len=('path_len', 'sum'),
                                   ms=('total_ms', 'sum'))
    g = t.loc['G_DSTAR'] if 'G_DSTAR' in t.index else None
    if g is not None:
      t['edges_vs_G_DSTAR'] = t['edges'] / g['edges']; t['path_vs_G_DSTAR'] = t['path_len'] / g['path_len']
      t['ms_vs_G_DSTAR'] = t['ms'] / g['ms']
    ok = cl_g.groupby(EP)['success'].min()
    allok = ok[ok == 1].index
    w = cl_g.set_index(EP).loc[lambda x: x.index.isin(allok)].groupby('policy')['total_edges'].sum()
    t['edges_all_success_subset_vs_G_DSTAR'] = w / w.get('G_DSTAR', np.nan)
    out['closed_loop'] = t.reset_index().to_dict(orient='records')
    out['closed_loop_policies_below_99pct_success'] = t.index[t['success'] < 0.99].tolist()
    out['episodes_all_policies_succeeded'] = int(len(allok))
  return out


def h6(ep_g, cl_g, gname):
  if cl_g is None or not len(cl_g):
    return None
  w = cl_g.pivot_table(index=EP, columns='policy', values='total_edges', aggfunc='first').dropna()
  common = w.index
  sub = ep_g.set_index(EP).loc[lambda x: x.index.isin(common)]
  pols = [p for p in OPERATIONAL_PAIRED if p in sub and CL_NAME.get(p, p) in w]
  pr = [sub[p].sum() / sub['G_DSTAR'].sum() for p in pols]
  cr = [w.loc[sub.index, CL_NAME.get(p, p)].sum() / w.loc[sub.index, 'G_DSTAR'].sum() for p in pols]
  tau = stats.kendalltau(pr, cr).statistic
  # cluster bootstrap of tau on the common sample
  rng = np.random.default_rng(SEED['tau'] + GROUP_IDX[gname])
  S = sub.reset_index(); W = w.loc[sub.index].reset_index(drop=True)
  taus = []
  cl = S['cluster'].values; fams = S['family'].values
  groups = {f: np.unique(cl[fams == f]) for f in np.unique(fams)}
  idx_of = pd.Series(np.arange(len(S))).groupby(cl).apply(list).to_dict()
  for _ in range(500):
    take = []
    for f, cls in groups.items():
      for c in rng.choice(cls, len(cls)):
        take += idx_of[c]
    s2 = S.iloc[take]; w2 = W.iloc[take]
    a = [s2[p].sum() / s2['G_DSTAR'].sum() for p in pols]
    b = [w2[CL_NAME.get(p, p)].sum() / w2['G_DSTAR'].sum() for p in pols]
    taus.append(stats.kendalltau(a, b).statistic)
  return dict(policies=pols, kendall_tau_b=float(tau), ci95=ci(np.array(taus)), common_episodes=int(len(sub)),
              consistent=bool(tau >= 0.7), paired_ratio=dict(zip(pols, map(float, pr))), closed_ratio=dict(zip(pols, map(float, cr))))


def run(ep, cl, v3_ep, ch, groups, cap):
  S = dict(groups={}, families_holm={})
  f1, f2, f34 = [], [], []
  for gname in groups:
    eg = ep[ep['group'] == gname]
    if not len(eg):
      continue
    cg = cl[cl['group'] == gname] if cl is not None and 'group' in cl else None
    R = dict(n_episodes=int(len(eg)), n_clusters=int(eg['cluster'].nunique()))
    R['gaps'] = gaps(eg, gname, v3_ep)
    R['H8'] = h8(eg, gname, cap)
    R['H9'] = h9(eg, cg, gname, ch)
    R['reporting'] = reporting(eg, cg)
    R['H6'] = h6(eg, cg, gname)
    sec = secondary(eg, cg, gname)
    R['secondary'] = sec
    if gname in ('G', 'P', 'N', 'V3'):
      f1.append((gname, R['H9']['p_group']))
      if R['H8']['cap_run']:
        f2.append((gname, R['H8']['cap_run']['p']))
      f34 += sec
    S['groups'][gname] = R
  if f1:
    adj = holm([p for _, p in f1])
    S['families_holm']['F1_H9'] = [dict(group=g, p=p, p_holm=float(a), adds_value=bool(a < 0.05)) for (g, p), a in zip(f1, adj)]
  if f2:
    adj = holm([p for _, p in f2])
    S['families_holm']['F2_H8'] = [dict(group=g, p=p, p_holm=float(a), below_margin=bool(a < 0.05),
                                        verdict='Delta below 1% on covered episodes' if a < 0.05 else 'inconclusive')
                                   for (g, p), a in zip(f2, adj)]
  for fam in ('F3', 'F4'):
    rows = [r for r in f34 if r['family'] == fam]
    if rows:
      adj = holm([r['p'] for r in rows])
      for r, a in zip(rows, adj):
        r['p_holm'] = float(a)
      S['families_holm'][fam] = rows
  return S


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--events'); ap.add_argument('--closed'); ap.add_argument('--v3-events', default=None)
  ap.add_argument('--choices-e2', default=os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'))
  ap.add_argument('--dry-run-v3', action='store_true'); ap.add_argument('--eo-cap', type=int, default=6)
  ap.add_argument('--out', required=True)
  a = ap.parse_args()
  ch = json.load(open(a.choices_e2, encoding='utf-8'))
  os.makedirs(a.out, exist_ok=True)
  if a.dry_run_v3:
    ep, _ = load_paired(os.path.join(BASE, 'results', 'v3_events', 'full_eval'), ch, v3=True)
    cl = load_closed(os.path.join(BASE, 'results', 'v3_closed_loop'), v3=True)
    # v3 closed loop has no MF runs: MF closed-loop rows are AR_DSTAR or G_DSTAR rows by the table decision (exact,
    # deterministic); E1 runs them explicitly and checks this identity.
    base = cl[cl['policy'].isin(['AR_DSTAR', 'G_DSTAR'])].copy()
    att = np.array([decide(ch, 'MF_OBS_DSTAR', dict(size=int(s), R=int(r))) for s, r in zip(base['size'], base['R'])])
    pick = base[(att & (base['policy'] == 'AR_DSTAR').values) | (~att & (base['policy'] == 'G_DSTAR').values)].copy()
    pick['policy'] = 'MF_OBS_DSTAR'
    cl = pd.concat([cl, pick], ignore_index=True)
    S = run(ep, cl, None, ch, ['V3'], a.eo_cap)
    S['status'] = 'DRY RUN on v3 held-out data (exploratory; already seen). MF closed loop derived from AR/G rows.'
    S['reproduction_targets'] = dict(OCU_gap_v3=0.06135510751271614, MF_OBS_share_repair=0.125)
  else:
    ep, _ = load_paired(a.events, ch)
    cl = load_closed(a.closed) if a.closed else None
    v3 = None
    if a.v3_events:
      v3, _ = load_paired(a.v3_events, ch, v3=True)
    if cl is not None:
      # GE5-style identity: explicit MF closed-loop runs equal the AR/G run chosen by the table
      chk = {}
      for name in ['MF_OBS_DSTAR', 'MF_OBS_FAM_DSTAR', 'MF_CELL_DSTAR']:
        m = cl[cl['policy'] == name]
        if not len(m):
          continue
        ar = cl[cl['policy'] == 'AR_DSTAR'].set_index('episode_key'); gd = cl[cl['policy'] == 'G_DSTAR'].set_index('episode_key')
        ref = np.where(m['mf_attempt'].values == 1, ar.loc[m['episode_key'], 'total_edges'].values,
                       gd.loc[m['episode_key'], 'total_edges'].values)
        chk[name] = int((ref != m['total_edges'].values).sum())
      if any(chk.values()):
        raise SystemExit(f'MF closed-loop identity failed: {chk}')
    S = run(ep, cl, v3, ch, ['G', 'P', 'N', 'S'], a.eo_cap)
    S['status'] = 'E1 confirmatory analysis per the locally frozen protocol'
  S['joins'] = LOG; S['seeds'] = SEED; S['B'] = dict(test=B_TEST, descriptive=B_DESC)
  with open(os.path.join(a.out, 'cplus_summary.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
  print(json.dumps(S.get('families_holm'), indent=1, default=str))


if __name__ == '__main__':
  main()
