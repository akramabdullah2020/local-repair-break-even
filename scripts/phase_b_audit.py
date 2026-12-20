"""Phase B audit (B-Audit): checks and re-statements of the v3 results without new main runs.

  python scripts/phase_b_audit.py --out results/v3_audit

Parts
  1. representativeness of the resource samples (original timing / memory vs the D3 stratified sample)
  2. closed loop: ORACLE_U_DSTAR vs ARU_DSTAR identity; Kendall tau-b on the prespecified policy set and
     sensitivity sets (tie handling stated)
  3. H1 / H2 gaps with episode- and source-map-cluster CIs, coverage and the decision space
  4. H3a with the model-free baseline (train winner per cell) and exact McNemar tests
  5. one table for H1-H7 (raw p, Holm p, effect size, prespecified rule, final decision)
  6. independence of the held-out maps (v3 split vs exposure in v2 / Phase A)
  7. reproducibility: protocol, code, choices and predictor fingerprints against every run's metadata
  8. D3 resource results (if the D3 runs exist) compared with the original samples
Nothing here changes a hypothesis, a decision rule or an original result file.
"""
import argparse, glob, hashlib, json, os, sys

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, 'scripts'))
import analyze_v3 as A  # noqa: E402
from analyze_v2 import holm, rank_biserial  # noqa: E402
from review_analyses import boot_ratio, wilson  # noqa: E402

EP = A.EP
CELL = A.CELL
GEN = ('random', 'rooms')
R = lambda *p: os.path.join(BASE, *p)  # noqa: E731


def sha(path):
  return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def wilcox_full(x, y):
  """Wilcoxon signed-rank (zero_method='wilcox'). Returns p and, when p underflows to 0 in double
  precision, log10 p from the normal approximation with the same tie / zero handling."""
  x = np.asarray(x, float); y = np.asarray(y, float); d = x - y
  if not (d != 0).any():
    return dict(p=1.0, log10_p=0.0, n_nonzero=0)
  r = stats.wilcoxon(x, y, zero_method='wilcox')
  p = float(r.pvalue)
  if p > 0:
    return dict(p=p, log10_p=float(np.log10(p)), n_nonzero=int((d != 0).sum()))
  dz = d[d != 0]; n = len(dz); rk = stats.rankdata(np.abs(dz))
  wp = rk[dz > 0].sum(); mu = n * (n + 1) / 4
  _, cnt = np.unique(np.abs(dz), return_counts=True)
  var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
  z = (wp - mu) / np.sqrt(var)
  lp = (np.log(2) + stats.norm.logsf(abs(z))) / np.log(10)
  return dict(p=0.0, log10_p=float(lp), n_nonzero=n, z=float(z))


def holm_log(log10_p):
  """Holm on log10 p (exact for underflowed values): adj_k = max_{j<=k} (m-j+1) p_(j), capped at 1."""
  lp = np.asarray(log10_p, float); m = len(lp); order = np.argsort(lp); adj = np.empty(m); run = -np.inf
  for i, k in enumerate(order):
    run = max(run, np.log10(m - i) + lp[k]); adj[k] = min(0.0, run)
  return adj


def fmt_p(lp):
  if lp is None or (isinstance(lp, float) and np.isnan(lp)):
    return 'N/A'
  if lp >= -3:
    return f'{10 ** lp:.3g}'
  if lp > -300:
    m = 10 ** (lp - np.floor(lp)); return f'{m:.2g}e{int(np.floor(lp))}'
  return f'≈1e{int(np.floor(lp))} (<1e-300)'


# ----------------------------------------------------------------------------------------- 1
def representativeness(S, T):
  dims = ['blockage', 'map_type', 'size', 'R', 'seed']
  out = {}
  runs = {'closed_loop_main': 'results/v3_closed_loop', 'timing_original': 'results/v3_resources/timing',
          'memory_original': 'results/v3_resources/memory', 'timing_d3': 'results/v3_resources/timing_d3',
          'memory_d3': 'results/v3_resources/memory_d3'}
  rows = []
  for name, d in runs.items():
    f = R(d, 'episodes.csv')
    if not os.path.exists(f):
      out[name] = 'not run'; continue
    e = pd.read_csv(f); e = e[e['policy'] == e['policy'].iloc[0]]
    out[name] = dict(episodes=int(len(e)))
    for dim in dims:
      vc = e[dim].value_counts().sort_index()
      out[name][dim] = {str(k): int(v) for k, v in vc.items()}
      for k, v in vc.items():
        rows.append(dict(run=name, factor=dim, level=str(k), episodes=int(v), share=float(v / len(e))))
  pd.DataFrame(rows).to_csv(os.path.join(T, 'resource_sample_composition.csv'), index=False)
  S['representativeness'] = out


# ----------------------------------------------------------------------------------------- 2
def closed_loop_audit(S, T, ep_event, choices):
  cl = pd.read_csv(R('results/v3_closed_loop', 'episodes.csv')); cl = cl[cl['built'] == 1]
  a = cl[cl['policy'] == 'ARU_DSTAR'].set_index(EP).sort_index()
  b = cl[cl['policy'] == 'ORACLE_U_DSTAR'].set_index(EP).sort_index()
  cols = ['success', 'total_edges', 'dstar_edges', 'other_edges', 'path_len', 'steps', 'n_events', 'n_dstar_calls',
          'n_repair_ok', 'waits']
  ident = {c: float((a[c].values == b[c].values).mean()) for c in cols}
  # every failed unbounded attempt in the paired data costs edges? (the oracle skips a failure only
  # when it would cost nothing to try it; then the two policies coincide by construction)
  ev = pd.read_csv(R('results/v3_events/full_eval', 'events.csv'), usecols=['U_ok', 'U_edges'])
  fail = ev[ev['U_ok'] == 0]
  S['closed_loop_oracle_u'] = dict(episodes=int(len(a)), identical_share=ident,
                                   paired_failed_U_attempts=int(len(fail)),
                                   failed_U_attempts_with_zero_cost=int((fail['U_edges'] == 0).sum()))
  # Kendall tau-b, prespecified set = the 12 closed-loop policies of the protocol
  cs = S['_v3']['closed_loop']
  evr, clr = cs['event_level_ratio_same_episodes'], cs['closed_loop_ratio']
  pre = list(clr.keys())
  sets = {'prespecified_12': pre,
          'without_ORACLE_U_11': [p for p in pre if p != 'ORACLE_U_DSTAR'],
          'without_ORACLE_U_and_reference_10': [p for p in pre if p not in ('ORACLE_U_DSTAR', 'G_DSTAR')]}
  kt = {}
  for nm, ps in sets.items():
    x = np.array([evr[p] for p in ps]); y = np.array([clr[p] for p in ps])
    tb = stats.kendalltau(x, y, variant='b'); tc = stats.kendalltau(x, y, variant='c')
    n = len(ps); pairs = n * (n - 1) // 2
    conc = disc = tx = ty = txy = 0
    for i in range(n):
      for j in range(i + 1, n):
        dx = np.sign(x[i] - x[j]); dy = np.sign(y[i] - y[j])
        if dx == 0 and dy == 0: txy += 1
        elif dx == 0: tx += 1
        elif dy == 0: ty += 1
        elif dx == dy: conc += 1
        else: disc += 1
    # exact permutation p (one-sided, tau >= observed) over all orderings is infeasible for n = 12; use
    # 100000 random permutations of the closed-loop ranks
    rng = np.random.default_rng(0); obs = tb.statistic; ge = 0; B = 100000
    for _ in range(B):
      ge += stats.kendalltau(x, rng.permutation(y), variant='b').statistic >= obs - 1e-12
    discordant_pairs = [(ps[i], ps[j]) for i in range(n) for j in range(i + 1, n)
                        if np.sign(x[i] - x[j]) * np.sign(y[i] - y[j]) < 0]
    kt[nm] = dict(n_policies=n, pairs=pairs, concordant=conc, discordant=disc, tied_event_only=tx,
                  tied_closed_only=ty, tied_both=txy, tau_b=float(tb.statistic), p_asymptotic=float(tb.pvalue),
                  tau_c=float(tc.statistic), p_permutation_one_sided=(ge + 1) / (B + 1),
                  discordant_pairs=discordant_pairs, policies=ps)
  S['kendall'] = kt
  # closed-loop H6 table with all 12 policies
  summ = pd.DataFrame(cs['summary'])
  summ.to_csv(os.path.join(T, 'h6_closed_loop_12_policies.csv'), index=False)


# ----------------------------------------------------------------------------------------- 3
def oracle_gaps(S, ep):
  eid = ep[EP].astype(str).agg('|'.join, axis=1)
  sid = np.where(ep['map_type'].isin(GEN), eid, ep['map_type'] + '/' + ep['map_name'])
  out = {}
  for nm, num, mask in [('H1', 'OCU_DSTAR', np.ones(len(ep), bool)),
                        ('H2', 'EOU_total_edges', ep['EOU_covered'].values == 1)]:
    e = ep[mask]; ei = eid[mask]; si = sid[mask]
    a = A.gap_ci(e, num, 'ARU_DSTAR', ei.values); b = A.gap_ci(e, num, 'ARU_DSTAR', si, seed=1)
    out[nm] = dict(numerator=num, denominator='ARU_DSTAR (unbounded repair, then D* Lite on failure)',
                   definition=f'g = 1 - sum_episodes({num}) / sum_episodes(ARU_DSTAR)',
                   episodes=int(mask.sum()), of_episodes=int(len(ep)), coverage=float(mask.mean()),
                   sum_num=float(e[num].sum()), sum_den=float(e['ARU_DSTAR'].sum()),
                   gap=a['gap'], ci_episode=a['ci'], ci_source_map=b['ci'],
                   n_source_clusters=int(len(set(si))), rule='claim "within 5%" only if the upper 95% bound < 0.05',
                   decision_episode_ci=('supported' if a['ci'][1] < 0.05 else 'not supported'),
                   decision_source_map_ci=('supported' if b['ci'][1] < 0.05 else 'not supported'))
  out['H2']['myopic_gap_same_covered_episodes'] = float(1 - ep[ep['EOU_covered'] == 1]['OCU_DSTAR'].sum() /
                                                        ep[ep['EOU_covered'] == 1]['ARU_DSTAR'].sum())
  out['H2']['max_branches'] = int(ep['EOU_branches'].max())
  out['decision_space'] = ('At each event: the unbounded repair is tried first. If it fails, D* Lite is called '
                           '(no choice). If it succeeds, the oracle chooses between accepting the repaired path and '
                           'calling D* Lite instead. OCU chooses per event by the cheaper option along its own '
                           'history (myopic); EOU enumerates every accept/D* sequence of the episode (<= 6 '
                           'successful repairs, <= 64 branches). Not in the space: other radii, other budgets, '
                           'A* fallback, skipping the repair attempt, waiting, replanning timing.')
  S['oracle_gaps'] = out


# ----------------------------------------------------------------------------------------- 4
def h3a_model_free(S, T):
  c = pd.read_csv(R('results/v3_analysis/tables/break_even_cells_oos_mapsplit.csv'))
  out = {}
  for fb, g in c.groupby('fallback'):
    g = g.dropna(subset=['pays_true_ev', 'pays_true_tr'])
    truth = g['pays_true_ev'].astype(bool).values
    rules = {'original_p_star': g['pays_orig_tr'].astype(bool).values,
             'generalized_p_star_gen': g['pays_gen_tr'].astype(bool).values,
             'model_free_train_winner': g['pays_true_tr'].astype(bool).values,
             'always_repair': np.ones(len(g), bool), 'never_repair': np.zeros(len(g), bool)}
    res = {}
    for k, v in rules.items():
      ok = v == truth; n = len(ok); s = int(ok.sum())
      res[k] = dict(cells=n, correct=s, agreement=s / n, ci95_wilson=list(wilson(s, n)))
    mc = {}
    for a_, b_ in [('original_p_star', 'generalized_p_star_gen'), ('generalized_p_star_gen', 'model_free_train_winner'),
                   ('original_p_star', 'model_free_train_winner')]:
      mc[f'{a_}__vs__{b_}'] = A.mcnemar_exact(rules[a_] == truth, rules[b_] == truth)
    res['mcnemar'] = mc
    res['generalized_equals_train_winner_cells'] = float((rules['generalized_p_star_gen'] ==
                                                         rules['model_free_train_winner']).mean())
    out[fb] = res
  S['H3a_with_model_free'] = out


# ----------------------------------------------------------------------------------------- 5
def hypothesis_table(S, T, ep):
  """Holm family 1 = the 13 prespecified event-level comparisons of analyze_v3 (recomputed here with
  log-scale p to resolve underflow). Holm family 2 = the 22 closed-loop tests."""
  v3 = S['_v3']
  tt = pd.DataFrame(v3['tests_event_level'])
  lps = []
  for r in tt.itertuples():
    lps.append(wilcox_full(ep[r.policy], ep[r.versus])['log10_p'])
  tt['log10_p'] = lps; tt['log10_p_holm'] = holm_log(lps)
  # consistency with the stored p (where not underflowed)
  chk = tt[tt['p'] > 0]
  S['p_recompute_max_abs_log10_diff'] = float((np.log10(chk['p']) - chk['log10_p']).abs().max())
  eid = ep[EP].astype(str).agg('|'.join, axis=1)
  sid = np.where(ep['map_type'].isin(GEN), eid, ep['map_type'] + '/' + ep['map_name'])
  for i, r in tt.iterrows():
    e = boot_ratio(ep[r.policy], ep[r.versus], eid.values); s = boot_ratio(ep[r.policy], ep[r.versus], sid, seed=1)
    tt.loc[i, 'ci_ep_lo'] = e['ci_low']; tt.loc[i, 'ci_ep_hi'] = e['ci_high']
    tt.loc[i, 'ci_src_lo'] = s['ci_low']; tt.loc[i, 'ci_src_hi'] = s['ci_high']
  tt.to_csv(os.path.join(T, 'event_level_tests_logp.csv'), index=False)
  # secondary descriptive comparisons, outside both Holm families
  sec = []
  for x, y in [('K1_DSTAR', 'G_DSTAR'), ('K4_DSTAR', 'G_DSTAR'), ('K16_DSTAR', 'ARU_DSTAR'), ('A_DSTAR', 'K16_DSTAR'),
               ('A_DSTAR', 'ARU_DSTAR')]:
    w = wilcox_full(ep[x], ep[y]); e = boot_ratio(ep[x], ep[y], eid.values); s = boot_ratio(ep[x], ep[y], sid, seed=1)
    sec.append(dict(policy=x, versus=y, ratio=e['ratio'], ci_episode=[e['ci_low'], e['ci_high']],
                    ci_source_map=[s['ci_low'], s['ci_high']], rank_biserial=rank_biserial(ep[x], ep[y]),
                    log10_p=w['log10_p'], note='descriptive, outside the Holm families (not prespecified)'))
  S['secondary_descriptive'] = sec
  cl = pd.DataFrame(v3['closed_loop']['tests'])
  w_ = pd.read_csv(R('results/v3_closed_loop', 'episodes.csv')); w_ = w_[w_['built'] == 1]
  W = w_.pivot_table(index=EP, columns='policy', values='total_edges').dropna()
  L = w_.pivot_table(index=EP, columns='policy', values='path_len').loc[W.index]
  lps = [wilcox_full((W if r.metric == 'total_edges' else L)[r.policy],
                     (W if r.metric == 'total_edges' else L)['G_DSTAR'])['log10_p'] for r in cl.itertuples()]
  cl['log10_p'] = lps; cl['log10_p_holm'] = holm_log(lps)
  cl.to_csv(os.path.join(T, 'closed_loop_tests_logp.csv'), index=False)
  S['_tt'] = tt; S['_cl'] = cl


def build_table(S, T):
  tt, cl, og, h3, kt = S['_tt'], S['_cl'], S['oracle_gaps'], S['H3a_with_model_free'], S['kendall']
  v3 = S['_v3']; rows = []

  def tr(pol, vs):
    r = tt[(tt.policy == pol) & (tt.versus == vs)].iloc[0]
    return r

  def add(h, metric, base, est, ci, p, ph, eff, rule, dec):
    rows.append({'Hypothesis': h, 'Metric': metric, 'Baseline': base, 'Point Estimate': est, '95% CI': ci,
                 'Raw p': p, 'Holm p': ph, 'Effect Size': eff, 'Prespecified Decision Rule': rule,
                 'Final Decision': dec})

  ci = lambda a, b: f'[{a:.4f}, {b:.4f}]'  # noqa: E731
  h1 = og['H1']
  add('H1', 'g1 = 1 − ΣOCU/ΣARU_DSTAR (17,472 حلقة)', 'ARU_DSTAR', f"{h1['gap']:.4f}",
      f"حلقة {ci(*h1['ci_episode'])}؛ خريطة مصدر {ci(*h1['ci_source_map'])}", 'N/A (فاصل ثقة)', 'N/A',
      'N/A', 'الحد الأعلى < 0.05 ⇒ «ضمن 5%»', 'غير مدعوم: الحد الأعلى > 0.05')
  r = tr('OCU_DSTAR', 'ARU_DSTAR')
  add('H1 (اختبار مساند)', 'Wilcoxon على تكلفة الحلقة', 'ARU_DSTAR', f'نسبة {r.ratio:.4f}',
      f"خريطة مصدر {ci(r.ci_src_lo, r.ci_src_hi)}", fmt_p(r.log10_p), fmt_p(r.log10_p_holm),
      f'rb = {r.rank_biserial:.3f}', 'العائلة 1 (Holm)', 'OCU أرخص (لا يغير قرار H1)')
  r = tr('OCB_DSTAR', 'ORACLE_DSTAR')
  add('H1 (فحص اتساق)', 'OCB مقابل ORACLE_DSTAR (الإصلاح المقيد)', 'ORACLE_DSTAR', f'نسبة {r.ratio:.4f}',
      f"خريطة مصدر {ci(r.ci_src_lo, r.ci_src_hi)}", fmt_p(r.log10_p), fmt_p(r.log10_p_holm),
      f'rb = {r.rank_biserial:.3f}', 'العائلة 1 (Holm)', 'فرق 0.1%: Oracle النجاح وحده قريب من الحد المقيد')
  h2 = og['H2']
  add('H2', f"g2 = 1 − ΣEOU/ΣARU_DSTAR على المغطاة ({h2['episodes']} من {h2['of_episodes']} = {h2['coverage']:.1%})",
      'ARU_DSTAR', f"{h2['gap']:.4f}", f"حلقة {ci(*h2['ci_episode'])}؛ خريطة مصدر {ci(*h2['ci_source_map'])}",
      'N/A (فاصل ثقة)', 'N/A', 'N/A', 'الحد الأعلى < 0.05 ⇒ «ضمن 5%»، مع ذكر التغطية',
      'غير مدعوم: الحد الأعلى > 0.05')
  for fb, lab in [('astar', 'A*'), ('dstar', 'D* Lite')]:
    x = h3[fb]
    for k, nm in [('original_p_star', 'الأصلية p*'), ('generalized_p_star_gen', 'المعممة p*_gen'),
                  ('model_free_train_winner', 'Model-Free: فائز التدريب لكل خلية'),
                  ('always_repair', 'Model-Free: إصلاح دائمًا'), ('never_repair', 'Model-Free: بديل دائمًا')]:
      y = x[k]
      add('H3a', f'اتفاق الخلايا خارج العينة، بديل {lab} (576 خلية)', 'N/A (قاعدة قرار)',
          f"{y['agreement']:.4f} ({y['correct']}/{y['cells']})", ci(*y['ci95_wilson']) + ' Wilson', 'N/A', 'N/A',
          'N/A', 'McNemar الدقيق: تفوق المعممة فقط إذا p < 0.05 لصالحها', nm)
    for pair, m in x['mcnemar'].items():
      a_, b_ = pair.split('__vs__')
      add('H3a (McNemar)', f'{a_} مقابل {b_}، بديل {lab}', b_, f"تنافر {m['only_first_correct']} مقابل {m['only_second_correct']}",
          'N/A', f"{m['p']:.3g}", 'N/A (خارج عائلتي Holm)', f"تنافر {m['only_first_correct']}:{m['only_second_correct']}",
          'p < 0.05 لصالح المعممة', 'لا دليل على تفوق تنبؤي')
  for vs in ['PRED_DSTAR', 'PREDTAU_DSTAR']:
    r = tr('PREDGEN_DSTAR', vs)
    add('H3b', 'تكلفة الحلقة (PREDGEN / المقارن)', vs, f'{r.ratio:.5f}', f"خريطة مصدر {ci(r.ci_src_lo, r.ci_src_hi)}",
        fmt_p(r.log10_p), fmt_p(r.log10_p_holm), f'rb = {r.rank_biserial:+.3f} (موجب = PREDGEN أغلى)',
        'تفوق فقط إذا p_Holm < 0.05 والفرق لصالح المعممة',
        ('غير مدعوم: اختبار Wilcoxon دال ضد المعممة (rb > 0)' + ('؛ ومجموع التكلفة أقل بـ' + f'{(1 - r.ratio) * 100:.2f}%' +
         ' لكن فاصل الخريطة المصدر يشمل 1' if r.ratio < 1 else '؛ ومجموع التكلفة أعلى أيضًا')))
  for pol, vs in [('K16_DSTAR', 'G_DSTAR'), ('K16_DSTAR', 'AR_DSTAR')]:
    r = tr(pol, vs)
    add('H4', f'تكلفة الحلقة ({pol}/{vs})؛ m* = 16 من التدريب', vs, f'{r.ratio:.4f}',
        f"حلقة {ci(r.ci_ep_lo, r.ci_ep_hi)}؛ خريطة مصدر {ci(r.ci_src_lo, r.ci_src_hi)}", fmt_p(r.log10_p),
        fmt_p(r.log10_p_holm), f'rb = {r.rank_biserial:.3f}', 'الفاصل < 1 و p_Holm < 0.05',
        'مدعوم' if r.ci_src_hi < 1 and r.log10_p_holm < np.log10(0.05) else 'غير مدعوم')
  for pol, vs in [('A_DSTAR', 'AR_DSTAR'), ('A_DSTAR', 'G_DSTAR')]:
    r = tr(pol, vs)
    add('H5', f'تكلفة الحلقة ({pol}/{vs})', vs, f'{r.ratio:.4f}',
        f"حلقة {ci(r.ci_ep_lo, r.ci_ep_hi)}؛ خريطة مصدر {ci(r.ci_src_lo, r.ci_src_hi)}", fmt_p(r.log10_p),
        fmt_p(r.log10_p_holm), f'rb = {r.rank_biserial:.3f}', 'الفاصل < 1 و p_Holm < 0.05',
        'مدعوم' if r.ci_src_hi < 1 and r.log10_p_holm < np.log10(0.05) else 'غير مدعوم')
  k = kt['prespecified_12']
  add('H6', 'Kendall τ-b بين ترتيب السياسات (12 سياسة مسبقة)', 'N/A', f"{k['tau_b']:.4f}",
      'N/A', f"{k['p_asymptotic']:.2g} (تقاربي)؛ ≤ 1e-5 (تبديلي، 0 من 100000 تبديل)", 'N/A', f"τ نفسه؛ زوج متنافر واحد ({kt['prespecified_12']['discordant_pairs'][0][0]}/{kt['prespecified_12']['discordant_pairs'][0][1]})؛ زوج متعادل في الاثنين (ARU/ORACLE_U)",
      'τ ≥ 0.7 ⇒ «اتساق»؛ أي وصول < 99% يُذكر',
      f"اتساق (τ-b بدون ORACLE_U = {kt['without_ORACLE_U_11']['tau_b']:.4f})؛ كل السياسات 100% وصول")
  summ = {r['policy']: r for r in v3['closed_loop']['summary']}
  for p in ['OCU_DSTAR', 'ARU_DSTAR', 'ORACLE_U_DSTAR', 'K_DSTAR', 'A_DSTAR', 'ORACLE_DSTAR', 'PREDTAU_DSTAR',
            'PREDGEN_DSTAR', 'PRED_DSTAR', 'AR_DSTAR', 'G_ASTAR']:
    s = summ[p]; c = cl[(cl.policy == p) & (cl.metric == 'total_edges')].iloc[0]
    cp = cl[(cl.policy == p) & (cl.metric == 'path_len')].iloc[0]
    add(f'H6 (Closed-Loop): {p}', f"الحواف/G_DSTAR؛ طول المسار/G_DSTAR = {s['path_len_vs_dstar']:.4f}", 'G_DSTAR',
        f"{s['edges_vs_dstar']:.4f}", ci(s['edges_ci_low'], s['edges_ci_high']) + ' حلقة',
        f"حواف {fmt_p(c.log10_p)}؛ مسار {fmt_p(cp.log10_p)}",
        f"حواف {fmt_p(c.log10_p_holm)}؛ مسار {fmt_p(cp.log10_p_holm)}",
        f"rb حواف {c.rank_biserial:.3f}؛ مسار {cp.rank_biserial:.3f}", 'العائلة 2 (Holm)؛ وصفي ضمن H6',
        ('= ARU_DSTAR تمامًا (بالبناء)' if p == 'ORACLE_U_DSTAR' else
         ('الحواف غير دالة' if c.log10_p_holm >= np.log10(0.05) else 'دال')))
  cmp_ = {r['policy']: r for r in v3['compare_v2_phaseA_v3']}
  for p in ['G_ASTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'ORACLE_DSTAR']:
    r = cmp_[p]
    add(f'H7: {p}', 'نسبة السياسة إلى G_DSTAR: v3 (تقسيم الخرائط) مقابل v2', f"v2 = {r['v2']:.4f}", f"v3 = {r['v3']:.4f}",
        ci(*r['v3_ci_source_map']) + ' خريطة مصدر (v3)', 'N/A', 'N/A',
        f"فرق {r['v3'] - r['v2']:+.4f} ({(r['v3'] / r['v2'] - 1) * 100:+.1f}%)", 'وصفي، ولا قرار عليه',
        'وصفي: ' + ('قيمة v2 داخل فاصل v3' if r['v3_ci_source_map'][0] <= r['v2'] <= r['v3_ci_source_map'][1]
                    else 'قيمة v2 خارج فاصل v3'))
  tab = pd.DataFrame(rows)
  tab.to_csv(os.path.join(T, 'hypothesis_table_H1_H7.csv'), index=False, encoding='utf-8-sig')
  with open(os.path.join(T, 'hypothesis_table_H1_H7.md'), 'w', encoding='utf-8') as f:
    cols = list(tab.columns)
    f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for r in tab.itertuples(index=False):
      f.write('| ' + ' | '.join(str(v) for v in r) + ' |\n')
  S['hypothesis_table_rows'] = len(tab)


# ----------------------------------------------------------------------------------------- 6
def independence(S, T):
  key = ['map_type', 'map_name']
  load = lambda p: pd.read_csv(R(p, 'episodes.csv'), usecols=EP + ['map_name', 'built'])  # noqa: E731
  v3e, v3t = load('results/v3_events/full_eval'), load('results/v3_events/full_train')
  v2e, v2t = load('results/v2_events/full_eval'), load('results/v2_events/full_train')
  mai = lambda d: d[~d['map_type'].isin(GEN) & (d['built'] == 1)]  # noqa: E731
  s = lambda d: set(map(tuple, mai(d)[key].drop_duplicates().values))  # noqa: E731
  E3, T3, E2, T2 = s(v3e), s(v3t), s(v2e), s(v2t)
  rows = []
  for fam in sorted({k[0] for k in E3 | T3}):
    e3 = {k for k in E3 if k[0] == fam}
    rows.append(dict(family=fam, v3_eval_maps=len(e3), v3_train_maps=len({k for k in T3 if k[0] == fam}),
                     overlap_v3_train=len(e3 & T3), seen_in_v2_train=len(e3 & T2), seen_in_v2_eval=len(e3 & E2),
                     seen_in_v2_any=len(e3 & (T2 | E2)), never_in_v2=len(e3 - T2 - E2)))
  tab = pd.DataFrame(rows); tab.to_csv(os.path.join(T, 'independence_movingai.csv'), index=False)
  me = mai(v3e)
  ep_seen = me.apply(lambda r: (r['map_type'], r['map_name']) in (T2 | E2), axis=1)
  ep_seen_tr = me.apply(lambda r: (r['map_type'], r['map_name']) in T2, axis=1)
  # generated families: v3 eval episodes vs v2 eval episodes (same seeds -> same maps?)
  ge3 = pd.read_csv(R('results/v3_events/full_eval', 'episodes.csv'))
  ge2 = pd.read_csv(R('results/v2_events/full_eval', 'episodes.csv'))
  cmpc = ['ref_len', 'n_block_cells', 'n_events', 'dstar_total_edges_every']
  g3 = ge3[ge3['map_type'].isin(GEN)].set_index(EP)[cmpc]; g2 = ge2[ge2['map_type'].isin(GEN)].set_index(EP)[cmpc]
  j = g3.join(g2, lsuffix='_v3', rsuffix='_v2', how='inner')
  same = np.all([np.isclose(j[c + '_v3'], j[c + '_v2']) for c in cmpc], axis=0)
  # Moving AI episodes identical to a v2 episode (same configuration, same crop)
  m3 = ge3[~ge3['map_type'].isin(GEN)].set_index(EP)[cmpc + ['map_name']]
  m2 = ge2[~ge2['map_type'].isin(GEN)].set_index(EP)[cmpc + ['map_name']]
  jm = m3.join(m2, lsuffix='_v3', rsuffix='_v2', how='inner')
  same_m = (jm['map_name_v3'] == jm['map_name_v2']) & np.all([np.isclose(jm[c + '_v3'], jm[c + '_v2']) for c in cmpc], axis=0)
  S['independence'] = dict(
    movingai_v3_eval_maps=len(E3), movingai_v3_train_maps=len(T3), overlap_v3_eval_train=len(E3 & T3),
    movingai_v3_eval_maps_seen_in_v2=len(E3 & (T2 | E2)), movingai_v3_eval_maps_seen_in_v2_train=len(E3 & T2),
    movingai_eval_episodes=int(len(me)), movingai_eval_episodes_on_map_seen_in_v2=int(ep_seen.sum()),
    movingai_eval_episodes_on_map_seen_in_v2_train=int(ep_seen_tr.sum()),
    movingai_eval_episodes_identical_to_v2_episode=int(same_m.sum()),
    generated_eval_episodes=int(len(g3)), generated_matched_in_v2=int(len(j)),
    generated_identical_to_v2=int(same.sum()),
    note=('v3 split: no Moving AI source map is shared between v3 train and v3 eval (fitted parameters never saw '
          'an eval map). Researcher-level exposure: Phase A and v2 analysed episodes drawn from all maps, '
          'including many v3 eval maps; the generated-family eval episodes are the same as in v2.'))


# ----------------------------------------------------------------------------------------- 7
def reproducibility(S, T):
  frozen = {os.path.basename(p): sha(p) for p in sorted(glob.glob(R('docs/protocol_frozen/*.md')))}
  runs = ['results/v3_events/pilot', 'results/v3_events/pilot_pred', 'results/v3_events/pilot_pred2',
          'results/v3_events/full_train', 'results/v3_events/full_eval', 'results/v3_closed_loop_pilot',
          'results/v3_closed_loop_pilot2', 'results/v3_closed_loop', 'results/v3_resources/timing',
          'results/v3_resources/memory', 'results/v3_resources/timing_d3', 'results/v3_resources/memory_d3']
  inv = {v: k for k, v in frozen.items()}
  cur_code = None; rows = []
  sys.path.insert(0, BASE)
  from run import code_fingerprint  # noqa: E402
  cur_code = code_fingerprint()
  for d in runs:
    f = R(d, 'metadata.json')
    if not os.path.exists(f):
      continue
    m = json.load(open(f))
    rows.append(dict(run=d, created_utc=m.get('created_utc'), protocol=inv.get(m.get('protocol_sha256'), 'NOT FROZEN'),
                     protocol_sha256=m.get('protocol_sha256', '')[:12],
                     code_matches_current_src=(m.get('code_sha256') == cur_code),
                     predictor=m.get('predictor'), budget_mult=m.get('budget_mult')))
  ch = json.load(open(R('results/v3_events/choices.json')))
  pk = R('results/v3_events/predictor.pkl')
  ev_meta = json.load(open(R('results/v3_events/full_eval/metadata.json')))
  from datetime import datetime, timezone
  mt = datetime.fromtimestamp(os.path.getmtime(pk), timezone.utc).isoformat()
  S['reproducibility'] = dict(
    frozen_protocols=frozen, runs=rows, choices_sha256=sha(R('results/v3_events/choices.json')),
    predictor_pkl_sha256=sha(pk), predictor_pkl_mtime_utc=mt, eval_created_utc=ev_meta['created_utc'],
    choices_protocol_sha256=ch.get('protocol_sha256'), choices=dict((k, ch[k]) for k in ch if k != 'protocol_sha256'),
    working_protocol_sha256=sha(R('docs/v3_protocol.md')),
    limitation='code_sha256 covers src/*.py only; the runners (run_events.py, run_closed_loop.py) and analysis '
               'scripts are not fingerprinted in run metadata.')
  pd.DataFrame(rows).to_csv(os.path.join(T, 'run_fingerprints.csv'), index=False)


# ----------------------------------------------------------------------------------------- 8
def resources_d3(S, T):
  """Same statistics as analyze_v3.resources (ms percentiles per event; KiB = bytes / 1024), overall and per
  blockage type, for the original samples and the D3 stratified samples."""
  def lat(d):
    f = R(d, 'events.csv')
    if not os.path.exists(f):
      return None
    e = pd.read_csv(f); out = []
    for bl in ['all'] + sorted(e['blockage'].unique()):
      g0 = e if bl == 'all' else e[e['blockage'] == bl]
      for pol, g in g0.groupby('policy'):
        v = g['ms'].values
        out.append(dict(policy=pol, blockage=bl, events=len(v), episodes=int(g[EP].drop_duplicates().shape[0]),
                        p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)),
                        p99=float(np.percentile(v, 99)), max=float(v.max())))
    return pd.DataFrame(out)

  def mem(d):
    f = R(d, 'episodes.csv')
    if not os.path.exists(f):
      return None
    e = pd.read_csv(f); e = e[e['built'] == 1]; out = []
    for bl in ['all'] + sorted(e['blockage'].unique()):
      g0 = e if bl == 'all' else e[e['blockage'] == bl]
      for pol, g in g0.groupby('policy'):
        out.append(dict(policy=pol, blockage=bl, episodes=len(g), peak_kib_median=g['mem_peak'].median() / 1024,
                        peak_kib_max=g['mem_peak'].max() / 1024, retained_end_kib_median=g['mem_end'].median() / 1024,
                        retained_end_kib_max=g['mem_end'].max() / 1024))
    return pd.DataFrame(out)
  res = {}
  for nm, d, fn in [('timing_original', 'results/v3_resources/timing', lat), ('timing_d3', 'results/v3_resources/timing_d3', lat),
                    ('memory_original', 'results/v3_resources/memory', mem), ('memory_d3', 'results/v3_resources/memory_d3', mem)]:
    t = fn(d)
    if t is None:
      res[nm] = 'not run'; continue
    t.to_csv(os.path.join(T, f'{nm}.csv'), index=False)
    res[nm] = t[t['blockage'] == 'all'].drop(columns='blockage').to_dict(orient='records')
    res[nm + '_by_blockage'] = t[t['blockage'] != 'all'].to_dict(orient='records')
  S['resources_compare'] = res


def h3_error_direction(S, T):
  """Exploratory (not a test, no predictive claim): direction and cost of H3a cell errors."""
  c = pd.read_csv(R('results/v3_analysis/tables/break_even_cells_oos_mapsplit.csv'))
  rows = []
  for fb, g in c.groupby('fallback'):
    g = g.dropna(subset=['pays_true_ev'])
    truth = g['pays_true_ev'].astype(bool).values
    # cost of following the rule in the eval cell: RF_ev when repair is chosen, C_GD_ev otherwise
    w = g['n_ev'].values
    for nm, col in [('original', 'pays_orig_tr'), ('generalized', 'pays_gen_tr'), ('train_winner', 'pays_true_tr')]:
      d = g[col].astype(bool).values
      fp = (d & ~truth); fn = (~d & truth)
      cost_rule = np.where(d, g['RF_ev'], g['C_GD_ev']) * w
      cost_best = np.minimum(g['RF_ev'], g['C_GD_ev']) * w
      rows.append(dict(fallback=fb, rule=nm, cells=len(g),
                       err_repair_but_fallback_cheaper=int(fp.sum()), err_fallback_but_repair_cheaper=int(fn.sum()),
                       agreement_cells=float((d == truth).mean()),
                       agreement_weighted_by_events=float(((d == truth) * w).sum() / w.sum()),
                       events_in_error_cells=int(w[d != truth].sum()),
                       regret_share_of_best_cost=float((cost_rule.sum() - cost_best.sum()) / cost_best.sum())))
  t = pd.DataFrame(rows); t.to_csv(os.path.join(T, 'h3_error_direction_exploratory.csv'), index=False)
  S['H3_error_direction_exploratory'] = dict(
    rows=t.to_dict(orient='records'),
    note='exploratory, post hoc; weighted accuracy and regret were not prespecified and carry no test. '
         'No predictive superiority is claimed from them.')


def strict_json(S, O):
  """Publication copy of results/v3_analysis/summary.json: NaN/Infinity -> null, checked by a strict parser."""
  src = R('results/v3_analysis/summary.json')
  raw = open(src, encoding='utf-8').read()
  d = json.loads(raw)
  found = []

  def clean(o, path=''):
    if isinstance(o, float) and not np.isfinite(o):
      found.append(path); return None
    if isinstance(o, dict):
      return {k: clean(v, f'{path}/{k}') for k, v in o.items()}
    if isinstance(o, list):
      return [clean(v, f'{path}[{i}]') for i, v in enumerate(o)]
    return o
  out = clean(d)
  dst = os.path.join(O, 'v3_summary_publication.json')
  txt = json.dumps(out, indent=1, allow_nan=False, ensure_ascii=False)
  open(dst, 'w', encoding='utf-8').write(txt)

  def bad(c):
    raise ValueError(f'non-standard constant {c}')
  json.loads(open(dst, encoding='utf-8').read(), parse_constant=bad)
  S['strict_json'] = dict(source=os.path.relpath(src, BASE), source_sha256=sha(src), output=os.path.relpath(dst, BASE),
                          output_sha256=sha(dst), replaced_with_null=found, strict_parse='ok',
                          note='the original summary.json is kept unchanged')


def main():
  ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/v3_audit'); a = ap.parse_args()
  O = R(a.out); T = os.path.join(O, 'tables'); os.makedirs(T, exist_ok=True)
  S = {'_v3': json.load(open(R('results/v3_analysis/summary.json')))}
  choices = json.load(open(R('results/v3_events/choices.json')))
  ev = pd.read_csv(R('results/v3_events/full_eval', 'events.csv'))
  ev = ev.merge(pd.read_csv(R('results/v3_events/full_eval', 'episodes.csv'))[EP + ['map_name']].drop_duplicates(),
                on=EP + ['map_name'], how='left') if 'map_name' in ev else ev
  c = A.v3_policy_costs(ev); ep = A.episode_table(ev, c)
  epi = pd.read_csv(R('results/v3_events/full_eval', 'episodes.csv'))
  epi = epi[epi['built'] == 1][EP + ['EOU_total_edges', 'EOU_covered', 'EOU_branches']]
  ep = ep.merge(epi, on=EP, how='left')
  representativeness(S, T); print('1 done')
  closed_loop_audit(S, T, ep, choices); print('2 done')
  oracle_gaps(S, ep); print('3 done')
  h3a_model_free(S, T); print('4 done')
  hypothesis_table(S, T, ep); build_table(S, T); print('5 done')
  independence(S, T); print('6 done')
  reproducibility(S, T); print('7 done')
  resources_d3(S, T); print('8 done')
  h3_error_direction(S, T); strict_json(S, O); print('9 done')
  for k in ['_v3', '_tt', '_cl']:
    S.pop(k)
  def conv(o):
    if hasattr(o, 'item'):
      o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
      return None
    return o if isinstance(o, (int, float, bool)) else str(o)
  def san(o):
    if isinstance(o, dict):
      return {str(k): san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
      return [san(v) for v in o]
    return conv(o) if not isinstance(o, str) else o
  txt = json.dumps(san(S), indent=1, allow_nan=False, ensure_ascii=False)
  open(os.path.join(O, 'audit_summary.json'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
  main()
