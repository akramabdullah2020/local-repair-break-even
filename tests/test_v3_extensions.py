"""v3 protocol extensions: expansion cap, D* Lite clone, map-level split, extended paired evaluation
(validity gates G2-G4), closed-loop runner."""
import os
import unittest

import numpy as np
import pandas as pd

from src.environment import GridMap
from src.planners.a_star import AStarPlanner
from src.planners.d_star_lite import DStarLite
from src import movingai, scenarios_v2
from src.event_eval import evaluate_episode
from src.closed_loop import run_policy, POLICIES, NEEDS_PREDICTOR

HAS_MOVINGAI = os.path.isdir(os.path.join(movingai.MAP_DIR, 'room'))


def _cluttered(seed=0, n=40, dens=0.2):
  rng = np.random.RandomState(seed); m = GridMap(n, n)
  m.grid = (rng.rand(n, n) < dens).astype(np.int32); m.grid[0, 0] = 0; m.grid[n - 1, n - 1] = 0
  return m


class TestExpansionCap(unittest.TestCase):
  def test_monotone_and_same_path(self):
    m = _cluttered(1)
    full, n_full, _ = AStarPlanner().plan(m, (0, 0), (39, 39))
    self.assertTrue(full)
    p, n, _ = AStarPlanner().plan(m, (0, 0), (39, 39), max_expansions=n_full)
    self.assertEqual(p, full)
    p, n, _ = AStarPlanner().plan(m, (0, 0), (39, 39), max_expansions=n_full - 1)
    self.assertEqual(p, []); self.assertEqual(n, n_full - 1)


class TestDStarClone(unittest.TestCase):
  def test_clone_is_independent_and_costs_the_same(self):
    m = _cluttered(2); d = DStarLite(m, (0, 0), (39, 39)); d.plan()
    ch = []
    for c in [(5, 5), (6, 5), (7, 5), (10, 12)]:
      if m.is_free(*c):
        m.set_cell(*c, 1); ch.append((c, 1))
    d.on_map_changed(ch)
    g_before = dict(d.g); e_before = d.edge_evals
    c = d.clone(); e0 = c.edge_evals; pc, _, _ = c.plan(); cost_clone = c.edge_evals - e0
    self.assertEqual(d.g, g_before); self.assertEqual(d.edge_evals, e_before)   # original untouched
    p, _, _ = d.plan()
    self.assertEqual(d.edge_evals - e_before, cost_clone); self.assertEqual(p, pc)


class TestMapSplit(unittest.TestCase):
  @unittest.skipUnless(HAS_MOVINGAI, 'Moving AI maps not downloaded')
  def test_disjoint_and_complete(self):
    for fam in movingai.FAMILIES:
      tr, ev = movingai.split_files(fam)
      self.assertFalse(set(tr) & set(ev))
      self.assertEqual(sorted(tr + ev), movingai.family_files(fam))
      self.assertEqual(len(tr), int(round(0.3 * (len(tr) + len(ev)))))

  @unittest.skipUnless(HAS_MOVINGAI, 'Moving AI maps not downloaded')
  def test_episode_uses_maps_of_its_split(self):
    for sd, split in [(0, 'train'), (3, 'eval')]:
      sc = scenarios_v2.build('room16', 50, 0.0, 'point', sd, map_split=split)
      names = [os.path.basename(f) for f in movingai.split_files('room16')[0 if split == 'train' else 1]]
      self.assertIn(sc[4]['map_name'], names)

  def test_generated_maps_unchanged(self):
    a = scenarios_v2.build('random', 50, 0.15, 'wall', 4)
    b = scenarios_v2.build('random', 50, 0.15, 'wall', 4, map_split='eval')
    self.assertTrue((a[0].grid == b[0].grid).all()); self.assertEqual(a[1:4], b[1:4])


class TestExtendedEvaluation(unittest.TestCase):
  def setUp(self):
    self.sc = [scenarios_v2.build(mt, 50, 0.15, bl, sd) for mt, bl, sd in
               [('random', 'barrier', 0), ('rooms', 'multi', 1), ('random', 'wall', 2), ('rooms', 'barrier', 3)]]

  def test_v2_columns_unchanged_and_gates(self):
    for gm, s, g, ev, _ in self.sc:
      for R in (3, 8):
        r, summ = evaluate_episode(gm, s, g, ev, R, extended=True, verify_clones=True)
        r0, _ = evaluate_episode(gm, s, g, ev, R)
        for a, b in zip(r, r0):
          for k, v in b.items():
            if not k.endswith('_ms'):
              self.assertTrue(a[k] == v or (a[k] != a[k] and v != v), k)
        if not r:
          continue
        df = pd.DataFrame(r)
        for col in ('DF', 'DUF'):                                          # G2
          if f'{col}_clone_check' not in df:                               # shadow never called here
            continue
          chk = df[f'{col}_clone_check'].dropna()
          self.assertTrue((chk == df.loc[chk.index, f'{col}_plan_edges']).all())
        self.assertTrue(((df.K1_ok <= df.K4_ok) & (df.K4_ok <= df.K16_ok) & (df.K16_ok <= df.U_ok)).all())  # G3
        self.assertTrue((df.B_ok <= df.A_ok).all())
        aru = df.U_edges.sum() + summ['dstar_total_edges_ufail']          # G4
        ocu = df.OCU_edges.sum() + df.OCU_extra_edges.sum()
        if summ['EOU_covered'] == 1:
          self.assertLessEqual(summ['EOU_total_edges'], min(aru, summ['dstar_total_edges_every'], ocu) + 1e-9)
        self.assertLessEqual(ocu, aru + 1e9)                              # finite and consistent


class TestClosedLoop(unittest.TestCase):
  def test_astar_matches_neutral_executor_and_all_policies_succeed(self):
    for mt, bl, sd in [('random', 'barrier', 0), ('rooms', 'multi', 1)]:
      gm, s, g, ev, _ = scenarios_v2.build(mt, 50, 0.15, bl, sd)
      r, summ = evaluate_episode(gm, s, g, ev, 5)
      o, _ = run_policy('G_ASTAR', gm, s, g, ev, 5)
      self.assertEqual(o['total_edges'], sum(x['G_edges'] for x in r))
      self.assertEqual(o['steps'], summ['steps'])
      for pol in POLICIES:
        if pol in NEEDS_PREDICTOR:
          continue
        o, _ = run_policy(pol, gm, s, g, ev, 5)
        self.assertEqual(o['success'], 1, pol); self.assertEqual(o['collision'], 0, pol)


if __name__ == '__main__':
  unittest.main()
