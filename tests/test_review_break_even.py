"""Generalized break-even condition and event cost-aware oracle (review of manuscript v2, P0.1/P0.4)."""
import unittest

import numpy as np
import pandas as pd

from src.policies import (break_even_components, generalized_break_even_table, cost_aware_oracle,
                          exact_policy_costs, RepairPredictor, FEATURES)


def toy():
  """Two cells; cell 'b' has failures on events where the fallback is expensive (selection effect)."""
  n = 8
  df = pd.DataFrame({
    'cell': ['a'] * 4 + ['b'] * 4,
    'B_ok':     [1, 1, 0, 0, 1, 1, 0, 0],
    'B_edges':  [20, 20, 30, 30, 20, 20, 30, 30],
    'B_dL':     [1.0, 0.0, np.nan, np.nan, 2.0, 0.0, np.nan, np.nan],
    'U_ok':     [1, 1, 0, 1, 1, 0, 1, 1],
    'U_edges':  [50, 120, 0, 40, 60, 0, 30, 30],
    'U_dL':     [0.5, 0.0, np.nan, 1.0, 0.0, np.nan, 3.0, 0.0],
    'G_edges':  [100, 100, 100, 100, 50, 50, 160, 160],
    'D_edges':  [40, 40, 40, 40, 20, 20, 60, 60],
    'DF_edges': [np.nan, np.nan, 50, 50, np.nan, np.nan, 70, 80],
    'DUF_edges': [np.nan, np.nan, 45, np.nan, np.nan, 25, np.nan, np.nan],
  })
  for c in ['D', 'DF', 'DUF']:
    df[f'{c}_extra_edges'] = 0
  df.loc[n - 1, 'DF_extra_edges'] = 10
  return df


class TestGeneralizedBreakEven(unittest.TestCase):
  def test_components_sum_to_policy_costs(self):
    df = toy(); c = exact_policy_costs(df)
    for rep, fb, pol, direct in [('B', 'astar', 'AR_ASTAR', 'G_ASTAR'), ('B', 'dstar', 'AR_DSTAR', 'G_DSTAR'),
                                 ('U', 'astar', 'ARU_ASTAR', 'G_ASTAR'), ('U', 'dstar', 'ARU_DSTAR', 'G_DSTAR')]:
      k = break_even_components(df, rep, fb)
      np.testing.assert_allclose(k['rf'], c[pol]); np.testing.assert_allclose(k['direct'], c[direct])

  def test_selection_effect_and_condition(self):
    t = generalized_break_even_table(toy(), 'cell', 'B', 'astar')
    b = t.loc['b']
    self.assertAlmostEqual(b['C_GD'], 105.0)        # mean A* cost in the cell
    self.assertAlmostEqual(b['C_GF'], 160.0)        # failures happen where A* is expensive
    self.assertAlmostEqual(b['p_star_orig'], 1 - 25 / 105)
    self.assertAlmostEqual(b['p_star_gen'], (105 - 25) / 160)
    # repair first: 25 + 0.5*160 = 105 = direct -> not strictly cheaper; original condition says it pays
    self.assertTrue(b['pays_orig']); self.assertFalse(b['pays_gen']); self.assertFalse(b['pays_true'])
    self.assertTrue((t['pays_gen'] == t['pays_true']).all())   # identity in sample

  def test_kappa_one_recovers_original(self):
    t = generalized_break_even_table(toy(), 'cell', 'B', 'astar')
    a = t.loc['a']                                   # A* cost constant in cell a -> kappa = 1
    self.assertAlmostEqual(a['kappa'], 1.0)
    self.assertAlmostEqual(a['p_star_gen'], a['p_star_orig'])

  def test_history_effect_dstar(self):
    t = generalized_break_even_table(toy(), 'cell', 'B', 'dstar')
    self.assertAlmostEqual(t.loc['b', 'C_GF'], (70 + 80 + 10) / 2)   # end-of-episode deferred work included

  def test_no_failures_in_group(self):
    df = toy(); df['B_ok'] = 1
    t = generalized_break_even_table(df, 'cell', 'B', 'astar')
    self.assertTrue(t['C_GF'].isna().all())
    self.assertTrue(t['pays_gen'].all())             # 20 < direct in both cells


class TestCostAwareOracle(unittest.TestCase):
  def test_never_worse_than_success_aware(self):
    df = toy()
    cost, choose = cost_aware_oracle(df, 'U', 'astar')
    sa = np.where(df['U_ok'] == 1, df['U_edges'], df['G_edges'])
    self.assertTrue((cost.values <= sa + 1e-12).all())
    self.assertEqual(cost.iloc[1], 100)              # successful repair (120) costlier than A* (100)
    self.assertFalse(choose.iloc[1])

  def test_lambda_penalises_longer_paths(self):
    df = toy()
    _, c0 = cost_aware_oracle(df, 'U', 'astar', lam=0)
    _, c1 = cost_aware_oracle(df, 'U', 'astar', lam=100)
    self.assertTrue(c0.iloc[6]); self.assertFalse(c1.iloc[6])   # 30 + 100*3 > 160


class TestPredictorFeatures(unittest.TestCase):
  def test_feature_subset(self):
    rng = np.random.default_rng(0); n = 300
    df = pd.DataFrame({f: rng.random(n) for f in FEATURES})
    df['B_ok'] = (df['splice_in_window'] > 0.5).astype(int)
    df['R'] = rng.choice([3, 5], n); df['size'] = 50; df['dist_to_goal'] = rng.random(n) * 40 + 1
    df['G_edges'] = 1000; df['D_edges'] = 200; df['B_edges'] = 50; df['DF_edges'] = 220.0
    m = RepairPredictor(['splice_in_window', 'R']).fit(df)
    self.assertEqual(m.clf.n_features_in_, 2)
    self.assertEqual(len(m.p_fail(df)), n)
    old = RepairPredictor().fit(df); del old.features     # pickles made before `features` existed
    self.assertEqual(len(old.p_fail(df)), n)


if __name__ == '__main__':
  unittest.main()
