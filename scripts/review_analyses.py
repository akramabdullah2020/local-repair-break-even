"""Analyses requested by the review of manuscript v2 (phase A of the revision plan).

Read-only on the existing event tables; every output goes to --out (default results/v3_review).

  A1  generalized break-even condition: E[C_RF] = C_L + p_fail * E[C_G^F | F] vs C_G^D
      (in sample, out of sample, decomposition of kappa = C_G^F / C_G^D into selection and history)
  A2  "free failure => always optimal": share of successful repairs that cost more than the fallback
  A3  oracles: success-aware (existing) vs event cost-aware; two definitions of the oracle gap
  A4  computation / path-length trade-off J = edges + lambda * dL (lambda fixed in advance)
  A5  statistics: cluster-robust logit, source-map cluster bootstrap, calibration, feature ablation
  A6  generalisation: leave-one-map-family-out, blockage-type sensitivity, train/eval map overlap

  python scripts/review_analyses.py --train results/v2_events/full_train \
      --eval results/v2_events/full_eval --out results/v3_review

Unit of analysis for policy ratios: the episode (events within an episode are dependent).
The predictor in results/v2_events/predictor.pkl was fitted on the training split only.
"""
import argparse, json, os, pickle, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score, brier_score_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.policies import (exact_policy_costs, generalized_break_even_table, break_even_components,  # noqa: E402
                          cost_aware_oracle, RepairPredictor, FEATURES)

CELL = ['map_type', 'size', 'R', 'blockage']
EPISODE = ['map_type', 'size', 'density', 'R', 'blockage', 'seed']
GENERATED = ['random', 'rooms']
LAMBDAS = [0, 10, 100, 1000, 10000]          # fixed before computing (edge evaluations per unit path length)
MIN_N = 5
N_BOOT = 2000

SURFACE = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; GRID = '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#7a5bd1', '#52514e']
plt.rcParams.update({
  'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
  'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
  'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
  'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 11,
  'axes.titleweight': 'bold', 'lines.linewidth': 2, 'legend.frameon': False, 'axes.axisbelow': True,
})


# ------------------------------------------------------------------ helpers
def wilson(k, n, z=1.959964):
  if n == 0:
    return [float('nan'), float('nan')]
  p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
  h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
  return [float(c - h), float(c + h)]


def agree(pred, true, w=None):
  ok = np.asarray(pred, bool) == np.asarray(true, bool)
  k, n = int(ok.sum()), int(len(ok))
  r = dict(cells=n, correct=k, agreement=k / n if n else float('nan'), ci95_wilson=wilson(k, n))
  if w is not None and n:
    r['weighted_by_events'] = float(np.average(ok, weights=w))
  p = np.asarray(pred, bool); t = np.asarray(true, bool)
  r['errors_pred_repair_but_fallback_cheaper'] = int((p & ~t).sum())
  r['errors_pred_fallback_but_repair_cheaper'] = int((~p & t).sum())
  return r


def episode_id(df):
  return df[EPISODE].astype(str).agg('|'.join, axis=1)


def source_cluster(df):
  """Moving AI crops share a source map; generated maps are unique per episode."""
  return np.where(df['map_type'].isin(GENERATED), episode_id(df), df['map_type'] + '/' + df['map_name'])


def boot_ratio(num, den, clusters, n_boot=N_BOOT, seed=0):
  """Ratio of sums with a cluster bootstrap (resampling whole clusters)."""
  d = pd.DataFrame({'a': num, 'b': den, 'c': clusters}).groupby('c')[['a', 'b']].sum()
  a, b = d['a'].values, d['b'].values
  rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), size=(n_boot, len(a)))
  r = a[idx].sum(1) / b[idx].sum(1)
  return dict(ratio=float(a.sum() / b.sum()), ci_low=float(np.percentile(r, 2.5)),
              ci_high=float(np.percentile(r, 97.5)), n_clusters=int(len(a)))


def ece(y, p, bins=10):
  y = np.asarray(y, float); p = np.asarray(p, float)
  edges = np.linspace(0, 1, bins + 1); b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
  rows = []
  for k in range(bins):
    m = b == k
    if m.any():
      rows.append(dict(bin=k, lo=edges[k], hi=edges[k + 1], n=int(m.sum()), mean_pred=float(p[m].mean()),
                       obs_rate=float(y[m].mean())))
  t = pd.DataFrame(rows)
  e = float((t['n'] * (t['mean_pred'] - t['obs_rate']).abs()).sum() / t['n'].sum())
  mce = float((t['mean_pred'] - t['obs_rate']).abs().max())
  return e, mce, t


def calibration_slope(y, p):
  """Logistic recalibration y ~ a + b * logit(p); perfect calibration: a = 0, b = 1."""
  p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); z = np.log(p / (1 - p)); y = np.asarray(y, float)
  X = np.c_[np.ones_like(z), z]
  def nll(w):
    s = X @ w; return np.sum(np.logaddexp(0, s) - y * s)
  w = optimize.minimize(nll, np.array([0.0, 1.0]), method='BFGS').x
  return float(w[0]), float(w[1])


def logit_cluster(X, y, names, clusters):
  """Unpenalised logit with model-based and cluster-robust (sandwich, CR1) standard errors."""
  X = np.c_[np.ones(len(X)), X]; names = ['intercept'] + list(names)
  def nll(b):
    z = X @ b; return np.sum(np.logaddexp(0, z) - y * z)
  def grad(b):
    p = 1 / (1 + np.exp(-(X @ b))); return X.T @ (p - y)
  b = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method='BFGS', options={'maxiter': 3000}).x
  p = 1 / (1 + np.exp(-(X @ b))); W = p * (1 - p)
  bread = np.linalg.pinv((X * W[:, None]).T @ X)
  se_model = np.sqrt(np.diag(bread))
  out = pd.DataFrame({'term': names, 'coef': b, 'odds_ratio': np.exp(b), 'se_model': se_model})
  S = X * (y - p)[:, None]
  for tag, cl in clusters.items():
    g = pd.DataFrame(S).groupby(np.asarray(cl)).sum().values
    G, n, k = len(g), len(y), X.shape[1]
    meat = g.T @ g * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(bread @ meat @ bread))
    out[f'se_{tag}'] = se; out[f'se_ratio_{tag}'] = se / se_model
    out[f'p_{tag}'] = 2 * stats.norm.sf(np.abs(b / se))
    out[f'n_clusters_{tag}'] = G
  return out


def j(obj):
  """json.dump helper for numpy scalars."""
  if isinstance(obj, (np.integer,)):
    return int(obj)
  if isinstance(obj, (np.floating,)):
    return float(obj)
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  raise TypeError(type(obj))


# ------------------------------------------------------------------ A1 generalized break-even
def a1(tr, ev, T, S):
  R = {}
  cell_rows = []
  for rep in ['B', 'U']:
    for fb in ['astar', 'dstar']:
      key = f'{rep}_{fb}'
      # pooled components and decomposition of kappa on the held-out split
      c = break_even_components(ev, rep, fb)
      F = c['F'] == 1
      direct_raw = ev['G_edges'] if fb == 'astar' else ev['D_edges']
      sel = float(direct_raw[F].mean() / direct_raw.mean())           # failures happen where planning is dearer/cheaper
      kap = float(c['after'].sum() / F.sum() / c['direct'].mean())
      R[key] = dict(n_events=int(len(c)), p_fail=float(F.mean()), C_L=float(c['L'].mean()),
                    C_GD=float(c['direct'].mean()), C_GF=float(c['after'].sum() / F.sum()), kappa=kap,
                    kappa_selection=sel, kappa_history=kap / sel,
                    C_L_when_fail=float(c.loc[F, 'L'].mean()), C_L_when_ok=float(c.loc[~F, 'L'].mean()))

      # in sample (held-out cells)
      E = generalized_break_even_table(ev, CELL, rep, fb); E = E[E['n'] >= MIN_N]
      R[key]['in_sample_original'] = agree(E['pays_orig'], E['pays_true'], E['n'])
      R[key]['in_sample_generalized'] = agree(E['pays_gen'], E['pays_true'], E['n'])
      R[key]['cell_kappa_quantiles'] = {q: float(E['kappa'].quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]}

      # out of sample: inputs from training cells, winner from held-out cells
      Tt = generalized_break_even_table(tr, CELL, rep, fb); Tt = Tt[Tt['n'] >= MIN_N]
      both = Tt.join(E, lsuffix='_tr', rsuffix='_ev', how='inner')
      # pooled kappa per perception radius on training (one correction factor per R)
      ctr = break_even_components(tr, rep, fb)
      kR = ctr.groupby(tr['R']).apply(lambda d: d['after'].sum() / max(d['F'].sum(), 1) / d['direct'].mean())
      kappa_R = both.index.get_level_values('R').map(kR).values
      pred_kR = (both['C_L_tr'] + both['p_fail_tr'] * kappa_R * both['C_GD_tr']) < both['C_GD_tr']
      preds = {'original': both['pays_orig_tr'], 'generalized_cell': both['pays_gen_tr'],
               'original_with_kappa_R': pred_kR, 'train_winner': both['pays_true_tr']}
      R[key]['out_of_sample'] = {k: agree(v, both['pays_true_ev'], both['n_ev']) for k, v in preds.items()}
      R[key]['out_of_sample']['note'] = ('generalized_cell equals train_winner by construction: with cell means '
                                         'the generalized expected cost is the measured repair-first cost')
      R[key]['kappa_by_R_train'] = {int(k): float(v) for k, v in kR.items()}

      # cost of acting on each per-cell prediction, scored on held-out events (vs D* Lite every event)
      ce = break_even_components(ev, rep, fb)
      ce = pd.concat([ev[CELL], ce], axis=1)
      ref = exact_policy_costs(ev)['G_DSTAR'].sum()
      lookup = pd.DataFrame(preds).astype(bool)
      lookup['oracle_cell'] = both['pays_true_ev'].values
      m = ce.merge(lookup.reset_index(), on=CELL, how='inner')
      R[key]['acting_cost_vs_dstar_every_event'] = dict(
        {k: float(np.where(m[k], m['rf'], m['direct']).sum() / ref) for k in lookup.columns},
        always_fallback=float(m['direct'].sum() / ref), always_repair_first=float(m['rf'].sum() / ref),
        events_scored=int(len(m)))
      out = both.reset_index(); out.insert(0, 'repair', rep); out.insert(1, 'fallback', fb)
      out['pred_original_with_kappa_R'] = pred_kR.values
      cell_rows.append(out)
  pd.concat(cell_rows).to_csv(os.path.join(T, 'a1_break_even_cells_oos.csv'), index=False)
  S['A1_generalized_break_even'] = R


# ------------------------------------------------------------------ A2 free failure and optimality
def a2(ev, T, S):
  R = {}
  for rep in ['U', 'B']:
    ok = ev[f'{rep}_ok'] == 1
    L = ev[f'{rep}_edges']; dL = ev[f'{rep}_dL'].fillna(0.0).clip(lower=0)
    fails = ~ok
    R[rep] = dict(n_success=int(ok.sum()), n_fail=int(fails.sum()),
                  mean_cost_of_failed_attempt=float(L[fails].mean()),
                  share_failed_attempts_with_zero_cost=float((L[fails] == 0).mean()))
    for fb, direct, exact in [('astar', ev['G_edges'], True), ('dstar_every_event_proxy', ev['D_edges'], False)]:
      worse = ok & (L > direct)
      loss = (L - direct)[worse]
      gain = (direct - L)[ok & (L <= direct)]
      d = dict(exact=exact, share_success_costlier=float(worse.sum() / ok.sum()),
               n_success_costlier=int(worse.sum()),
               mean_loss_edges=float(loss.mean()) if len(loss) else 0.0,
               p95_loss_edges=float(loss.quantile(0.95)) if len(loss) else 0.0,
               mean_loss_over_direct=float((loss / direct[worse].clip(lower=1)).mean()) if len(loss) else 0.0,
               total_loss_over_total_gain=float(loss.sum() / gain.sum()) if gain.sum() else float('nan'))
      for lam in LAMBDAS[1:]:
        d[f'share_success_costlier_lambda_{lam}'] = float((ok & (L + lam * dL > direct)).sum() / ok.sum())
      R[rep][fb] = d
  # episode level: always unbounded repair -> D* Lite vs D* Lite at every event
  c = exact_policy_costs(ev); eid = episode_id(ev)
  ep = pd.DataFrame({'a': c['ARU_DSTAR'], 'b': c['G_DSTAR'], 'e': eid}).groupby('e')[['a', 'b']].sum()
  R['episode_ARU_DSTAR_vs_G_DSTAR'] = dict(n_episodes=int(len(ep)), share_cheaper=float((ep.a < ep.b).mean()),
                                         share_equal=float((ep.a == ep.b).mean()),
                                         share_costlier=float((ep.a > ep.b).mean()))
  S['A2_free_failure'] = R


# ------------------------------------------------------------------ A3 oracles
def policy_table(ev):
  c = exact_policy_costs(ev)
  c['ORACLE_U_ASTAR'] = np.where(ev['U_ok'] == 1, ev['U_edges'], ev['G_edges'])
  for rep in ['B', 'U']:
    c[f'ORACLE_COST_{rep}_ASTAR'] = cost_aware_oracle(ev, rep, 'astar')[0]
    c[f'ORACLE_COST_{rep}_DSTAR_PROXY'] = cost_aware_oracle(ev, rep, 'dstar_proxy')[0]
  return c


def a3(ev, T, S):
  c = policy_table(ev); eid = episode_id(ev)
  rows = []
  for p in c.columns:
    r = boot_ratio(c[p], c['G_DSTAR'], eid); r['policy'] = p; rows.append(r)
  t = pd.DataFrame(rows)[['policy', 'ratio', 'ci_low', 'ci_high', 'n_clusters']]
  t.to_csv(os.path.join(T, 'a3_policy_costs_with_oracles.csv'), index=False)
  r = t.set_index('policy')['ratio']
  gap = {}
  for pol in ['PREDTAU_DSTAR', 'PRED_DSTAR']:
    gap[pol] = dict(
      ref_dstar=float((1 - r[pol]) / (1 - r['ORACLE_DSTAR'])),
      ref_always_bounded_repair=float((r['AR_DSTAR'] - r[pol]) / (r['AR_DSTAR'] - r['ORACLE_DSTAR'])))
  # how much the cost-aware oracle improves on the success-aware one (exact with A*)
  imp = {}
  for rep, sa in [('B', 'ORACLE_ASTAR'), ('U', 'ORACLE_U_ASTAR')]:
    ca = f'ORACLE_COST_{rep}_ASTAR'
    imp[rep] = dict(success_aware=float(c[sa].sum() / c['G_ASTAR'].sum()),
                    cost_aware=float(c[ca].sum() / c['G_ASTAR'].sum()),
                    relative_saving_of_cost_aware=float(1 - c[ca].sum() / c[sa].sum()),
                    share_events_where_they_differ=float((c[ca] < c[sa] - 1e-9).mean()))
  imp['U_dstar_proxy'] = dict(
    success_aware_exact=float(r['ORACLE_U_DSTAR']), cost_aware_proxy=float(r['ORACLE_COST_U_DSTAR_PROXY']),
    always_unbounded_repair_exact=float(r['ARU_DSTAR']),
    note='proxy uses the every-event D* Lite shadow as the direct cost; exact value needs plan step B1')
  S['A3_oracles'] = dict(oracle_gap_recovered=gap, cost_aware_vs_success_aware=imp,
                         ratios_vs_dstar={k: float(v) for k, v in r.items()})


# ------------------------------------------------------------------ A4 trade-off
def a4(ev, T, F, S):
  c = policy_table(ev)
  dB = ev['B_dL'].fillna(0.0).clip(lower=0) * (ev['B_ok'] == 1)
  dU = ev['U_dL'].fillna(0.0).clip(lower=0) * (ev['U_ok'] == 1)
  zero = pd.Series(0.0, index=ev.index)
  dl = {'G_ASTAR': zero, 'G_DSTAR': zero, 'AR_ASTAR': dB, 'AR_DSTAR': dB, 'ORACLE_ASTAR': dB, 'ORACLE_DSTAR': dB,
        'ARU_ASTAR': dU, 'ARU_DSTAR': dU, 'ORACLE_U_DSTAR': dU, 'ORACLE_U_ASTAR': dU,
        'RISK_DSTAR': dB * (ev['risk'] < 0.45)}
  for flag, name in [('pred_repair', 'PRED_DSTAR'), ('predtau_repair', 'PREDTAU_DSTAR')]:
    if flag in ev:
      dl[name] = dB * (ev[flag] == 1)
  ref = c['G_DSTAR'].sum(); n = len(ev)
  rows = []
  for p, d in dl.items():
    row = dict(policy=p, edges_vs_dstar=float(c[p].sum() / ref), mean_dL_per_event=float(d.mean()),
               share_events_longer=float((d > 1e-9).mean()))
    for lam in LAMBDAS:
      row[f'J_vs_dstar_lambda_{lam}'] = float((c[p] + lam * d).sum() / ref)
    rows.append(row)
  for lam in LAMBDAS:   # lambda-aware cost-aware oracle (exact with A*), one per lambda
    cost, choose = cost_aware_oracle(ev, 'U', 'astar', lam)
    d = dU * choose
    row = dict(policy=f'ORACLE_COST_U_ASTAR_lambda_{lam}', edges_vs_dstar=float((cost - lam * d).sum() / ref),
               mean_dL_per_event=float(d.mean()), share_events_longer=float((d > 1e-9).mean()))
    for lam2 in LAMBDAS:
      row[f'J_vs_dstar_lambda_{lam2}'] = float((cost - lam * d + lam2 * d).sum() / ref)
    rows.append(row)
  t = pd.DataFrame(rows); t.to_csv(os.path.join(T, 'a4_tradeoff.csv'), index=False)
  S['A4_tradeoff'] = dict(lambdas=LAMBDAS, n_events=n,
                          ranking_by_lambda={lam: t.sort_values(f'J_vs_dstar_lambda_{lam}')['policy'].head(6).tolist()
                                             for lam in LAMBDAS},
                          note='dL is the length increase of the replanned path at the event relative to the '
                               'optimal path; the executed-path effect needs the closed-loop experiment (B4)')
  # Pareto figure (policies only, without the lambda-oracle family except lambda 0)
  fig, ax = plt.subplots(figsize=(7.6, 4.8))
  show = t[~t['policy'].str.contains('lambda') | t['policy'].str.endswith('_0')].copy()
  show['x'] = show['mean_dL_per_event'].round(2); show['y'] = show['edges_vs_dstar'].round(3)
  pts = show.groupby(['x', 'y'])['policy'].apply(lambda s: ' = '.join(p.replace('_lambda_0', '') for p in s))
  pts = pts.reset_index()
  # Pareto-efficient: no other point is at least as good on both axes and better on one
  eff = [not ((pts['x'] <= r.x) & (pts['y'] <= r.y) & ((pts['x'] < r.x) | (pts['y'] < r.y))).any()
         for r in pts.itertuples()]
  pts['eff'] = eff
  nudge = {'PRED_DSTAR': (-10, -11), 'PREDTAU_DSTAR': (6, 4)}
  for r in pts.itertuples():
    ax.scatter(r.x, r.y, color=SERIES[0] if r.eff else SERIES[5], s=34, zorder=3)
    ax.annotate(r.policy, (r.x, r.y), textcoords='offset points', xytext=nudge.get(r.policy, (6, -10 if r.policy.startswith('ORACLE_COST') else 4)),
                fontsize=7.5, color=INK if r.eff else INK2, ha='right' if r.policy in ('PRED_DSTAR',) else 'left')
  ax.set_xlim(-0.15, max(pts['x']) * 1.35)
  ax.set_yscale('log')
  ax.set_xlabel('Mean path-length increase per blocking event (cells)')
  ax.set_ylabel('Edge evaluations relative to D* Lite (log)')
  ax.set_title('Computation vs path length (blue: Pareto-efficient)')
  fig.savefig(os.path.join(F, 'a4_pareto.png'), dpi=200, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------------ A5 statistics
def a5(tr, ev, T, F, S, predictor):
  R = {}
  # cluster-robust version of the paper's repair-failure logit (design factors)
  fam = np.where(ev['map_type'].isin(GENERATED), 'generated', 'movingai')
  X = pd.get_dummies(pd.DataFrame({'blockage': ev['blockage'], 'family': fam}), drop_first=True).astype(float)
  X['log2_size'] = np.log2(ev['size']); X['R'] = ev['R']
  lg = logit_cluster(X.values, (1 - ev['B_ok']).values.astype(float), list(X.columns),
                     {'episode': episode_id(ev).values, 'source_map': source_cluster(ev)})
  lg.to_csv(os.path.join(T, 'a5_failure_logit_clustered.csv'), index=False)
  R['logit_max_se_ratio'] = dict(episode=float(lg['se_ratio_episode'].max()),
                                 source_map=float(lg['se_ratio_source_map'].max()))
  R['logit_terms_not_significant_clustered'] = lg.loc[lg['p_source_map'] > 0.05, 'term'].tolist()

  # policy ratios: episode clusters vs source-map clusters
  c = exact_policy_costs(ev); eid = episode_id(ev); sid = source_cluster(ev)
  rows = []
  for p in ['G_ASTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'ORACLE_DSTAR', 'RISK_DSTAR']:
    if p in c:
      e = boot_ratio(c[p], c['G_DSTAR'], eid); s = boot_ratio(c[p], c['G_DSTAR'], sid, seed=1)
      rows.append(dict(policy=p, ratio=e['ratio'], ci_episode=[e['ci_low'], e['ci_high']],
                       ci_source_map=[s['ci_low'], s['ci_high']], n_episodes=e['n_clusters'],
                       n_source_clusters=s['n_clusters']))
  pd.DataFrame(rows).to_csv(os.path.join(T, 'a5_policy_ratio_ci_by_cluster.csv'), index=False)
  R['policy_ratio_ci'] = rows

  # calibration of the failure predictor on the held-out split
  y = (1 - ev['B_ok']).values; p = ev['pred_p'].values
  e, mce, bins = ece(y, p)
  a, b = calibration_slope(y, p)
  bins.to_csv(os.path.join(T, 'a5_reliability_bins.csv'), index=False)
  R['calibration'] = dict(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                          brier_base_rate=float(brier_score_loss(y, np.full_like(p, y.mean(), dtype=float))),
                          ece=e, mce=mce, calibration_intercept=a, calibration_slope=b)
  fig, (ax, ax2) = plt.subplots(2, 1, figsize=(5.6, 5.6), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
  ax.plot([0, 1], [0, 1], ls='--', color=INK2, lw=1)
  ax.plot(bins['mean_pred'], bins['obs_rate'], marker='o', color=SERIES[0])
  ax.set_ylabel('Observed failure rate'); ax.set_title(f'Reliability of the failure predictor (ECE {e:.3f})')
  ax2.bar((bins['lo'] + bins['hi']) / 2, bins['n'], width=0.09, color=SERIES[5])
  ax2.set_yscale('log'); ax2.set_xlabel('Predicted failure probability'); ax2.set_ylabel('Events')
  fig.savefig(os.path.join(F, 'a5_reliability.png'), dpi=200, bbox_inches='tight'); plt.close(fig)

  # feature ablation (fitted on training, scored on held-out; A* fallback cost is exact)
  variants = {
    'full': FEATURES,
    'no_splice_in_window': [f for f in FEATURES if f != 'splice_in_window'],
    'no_risk_components': [f for f in FEATURES if f not in ('risk_ratio', 'risk_prox', 'risk_bottle')],
    'no_window_geometry': [f for f in FEATURES if f not in ('splice_in_window', 'window_free')],
    'splice_in_window_and_R_only': ['splice_in_window', 'R'],
  }
  rows = []
  g_ref = ev['G_edges'].sum()
  for name, feats in variants.items():
    m = RepairPredictor(feats).fit(tr); pp = m.p_fail(ev)
    e2, _, _ = ece(y, pp)
    rows.append(dict(variant=name, n_features=len(feats), auc=float(roc_auc_score(y, pp)),
                     brier=float(brier_score_loss(y, pp)), ece=e2,
                     pred_astar_cost_vs_astar=float(m.cost(ev).sum() / g_ref)))
  t = pd.DataFrame(rows); t.to_csv(os.path.join(T, 'a5_feature_ablation.csv'), index=False)
  R['feature_ablation'] = rows
  S['A5_statistics'] = R


# ------------------------------------------------------------------ A6 generalisation
def a6(tr, ev, T, S):
  R = {}
  y_all = (1 - ev['B_ok']).values
  full = RepairPredictor().fit(tr)
  rows = []
  for fam in sorted(ev['map_type'].unique()):
    te = ev[ev['map_type'] == fam]; y = (1 - te['B_ok']).values
    m = RepairPredictor().fit(tr[tr['map_type'] != fam])
    for tag, mod in [('leave_family_out', m), ('all_families', full)]:
      pp = mod.p_fail(te)
      e, _, _ = ece(y, pp)
      rows.append(dict(family=fam, predictor=tag, n_events=int(len(te)), base_rate=float(y.mean()),
                       auc=float(roc_auc_score(y, pp)) if 0 < y.mean() < 1 else float('nan'),
                       brier=float(brier_score_loss(y, pp)), ece=e,
                       pred_astar_cost_vs_astar=float(mod.cost(te).sum() / te['G_edges'].sum())))
  pl = pd.DataFrame(rows); pl.to_csv(os.path.join(T, 'a6_lomfo_predictor.csv'), index=False)
  piv = pl.pivot(index='family', columns='predictor', values='auc')
  R['lomfo_predictor'] = dict(auc_leave_out_min=float(piv['leave_family_out'].min()),
                              auc_leave_out_median=float(piv['leave_family_out'].median()),
                              max_auc_drop=float((piv['all_families'] - piv['leave_family_out']).max()))

  # break-even condition for an unseen family: inputs from the other families (size x R x blockage)
  sub = ['size', 'R', 'blockage']
  rows = []
  for rep in ['B']:
    for fb in ['astar', 'dstar']:
      E = generalized_break_even_table(ev, CELL, rep, fb); E = E[E['n'] >= MIN_N].reset_index()
      Tw = generalized_break_even_table(tr, CELL, rep, fb); Tw = Tw[Tw['n'] >= MIN_N].reset_index()
      for fam in sorted(ev['map_type'].unique()):
        To = generalized_break_even_table(tr[tr['map_type'] != fam], sub, rep, fb)
        To = To[To['n'] >= MIN_N].reset_index()
        e = E[E['map_type'] == fam].merge(To, on=sub, suffixes=('', '_tr'))
        w = E[E['map_type'] == fam].merge(Tw[Tw['map_type'] == fam], on=CELL, suffixes=('', '_tr'))
        rows.append(dict(repair=rep, fallback=fb, family=fam, cells=len(e),
                         leave_out_original=float((e['pays_orig_tr'] == e['pays_true']).mean()),
                         leave_out_generalized=float((e['pays_gen_tr'] == e['pays_true']).mean()),
                         within_family_original=float((w['pays_orig_tr'] == w['pays_true']).mean()),
                         within_family_generalized=float((w['pays_gen_tr'] == w['pays_true']).mean())))
  bl = pd.DataFrame(rows); bl.to_csv(os.path.join(T, 'a6_lomfo_break_even.csv'), index=False)
  R['lomfo_break_even_mean'] = bl.groupby('fallback')[['leave_out_original', 'leave_out_generalized',
                                                      'within_family_original', 'within_family_generalized']
                                                     ].mean().to_dict(orient='index')

  # train/eval overlap of Moving AI source maps
  ov = {}
  for fam in sorted(set(ev['map_type']) - set(GENERATED)):
    a = set(tr.loc[tr['map_type'] == fam, 'map_name']); b = set(ev.loc[ev['map_type'] == fam, 'map_name'])
    ov[fam] = dict(train_maps=len(a), eval_maps=len(b), shared=len(a & b))
  R['source_map_overlap_train_eval'] = ov

  # blockage-type sensitivity (episode means per type, re-weighted with weights fixed in advance)
  c = exact_policy_costs(ev); eid = episode_id(ev)
  pols = [p for p in ['G_ASTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'ORACLE_DSTAR', 'G_DSTAR']
          if p in c]
  epi = pd.concat([ev[['blockage']], c[pols]], axis=1).assign(e=eid).groupby(['e', 'blockage'])[pols].sum()
  per_type = epi.groupby('blockage').mean()
  n_ep = epi.groupby('blockage').size()
  schemes = {'observed_episode_shares': (n_ep / n_ep.sum()).to_dict(),
             'equal': {b: 0.25 for b in per_type.index},
             'without_barrier': {b: (0 if b == 'barrier' else 1 / 3) for b in per_type.index},
             'barrier_only': {b: (1 if b == 'barrier' else 0) for b in per_type.index}}
  sens = {}
  for name, w in schemes.items():
    wv = pd.Series(w).reindex(per_type.index).fillna(0)
    tot = per_type.mul(wv, axis=0).sum()
    sens[name] = {p: float(tot[p] / tot['G_DSTAR']) for p in pols}
  ratio_type = per_type.div(per_type['G_DSTAR'], axis=0)
  ratio_type['share_events'] = ev['blockage'].value_counts(normalize=True)
  ratio_type['episodes'] = n_ep
  ratio_type.to_csv(os.path.join(T, 'a6_policy_ratio_by_blockage.csv'))
  R['blockage_reweighting'] = sens
  R['share_events_by_blockage'] = ev['blockage'].value_counts(normalize=True).to_dict()
  S['A6_generalisation'] = R


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--train', default='results/v2_events/full_train')
  ap.add_argument('--eval', default='results/v2_events/full_eval')
  ap.add_argument('--predictor', default='results/v2_events/predictor.pkl')
  ap.add_argument('--out', default='results/v3_review')
  a = ap.parse_args()
  T = os.path.join(a.out, 'tables'); F = os.path.join(a.out, 'figures')
  os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
  tr = pd.read_csv(os.path.join(a.train, 'events.csv'))
  ev = pd.read_csv(os.path.join(a.eval, 'events.csv'))
  assert (tr['split'] == 'train').all() and (ev['split'] == 'eval').all()
  assert set(tr['seed']).isdisjoint(set(ev['seed']))
  with open(a.predictor, 'rb') as f:
    predictor = pickle.load(f)
  S = dict(n_train_events=int(len(tr)), n_eval_events=int(len(ev)), min_cell_events=MIN_N, lambdas=LAMBDAS,
           n_boot=N_BOOT)
  a1(tr, ev, T, S); print('A1 done', flush=True)
  a2(ev, T, S); print('A2 done', flush=True)
  a3(ev, T, S); print('A3 done', flush=True)
  a4(ev, T, F, S); print('A4 done', flush=True)
  a5(tr, ev, T, F, S, predictor); print('A5 done', flush=True)
  a6(tr, ev, T, S); print('A6 done', flush=True)
  with open(os.path.join(a.out, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(S, f, indent=1, default=j)
  print(json.dumps(S, indent=1, default=j))


if __name__ == '__main__':
  main()
