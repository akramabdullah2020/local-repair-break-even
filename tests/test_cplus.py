"""Phase C+ additions: table policies, information interface, policy order, manifest scenarios."""
import os
import sys

import numpy as np
import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from src import scenarios_v2  # noqa: E402
from src.closed_loop import run_policy, MF_CONTEXT  # noqa: E402
from src.mf_rules import decide  # noqa: E402

CH = {'tables': {'obs': {'50|3': True, '50|5': False}, 'fam': {'maze|50|3': False},
                 'cell': {'random|50|3|wall': False}, 'cell_pooled': {'50|3|wall': True}}}


def test_decide_rules_and_fallbacks():
  assert decide(CH, 'MF_OBS_DSTAR', dict(size=50, R=3)) is True
  assert decide(CH, 'MF_OBS_DSTAR', dict(size=50, R=8)) is False                         # missing -> D* Lite
  assert decide(CH, 'MF_OBS_FAM_DSTAR', dict(size=50, R=3, family='maze512-1')) is False  # class table
  assert decide(CH, 'MF_OBS_FAM_DSTAR', dict(size=50, R=3, family='bg512')) is True       # no class -> OBS
  assert decide(CH, 'MF_CELL_DSTAR', dict(size=50, R=3, map_type='random', blockage='wall')) is False
  assert decide(CH, 'MF_CELL_DSTAR', dict(size=50, R=3, map_type='bg512', blockage='wall')) is True  # pooled


def _scenario():
  sc = scenarios_v2.build('random', 50, 0.15, 'wall', 3)
  assert sc is not None
  return sc


def test_mf_policy_matches_ar_or_g_and_refuses_extra_context():
  gm, s, g, ev, info = _scenario()
  ar, _ = run_policy('AR_DSTAR', gm, s, g, ev, 3)
  gd, _ = run_policy('G_DSTAR', gm, s, g, ev, 3)
  mf_t, _ = run_policy('MF_OBS_DSTAR', gm, s, g, ev, 3, mf_choices=CH, mf_ctx=dict(size=50, R=3))
  mf_f, _ = run_policy('MF_OBS_DSTAR', gm, s, g, ev, 5, mf_choices=CH, mf_ctx=dict(size=50, R=5))
  gd5, _ = run_policy('G_DSTAR', gm, s, g, ev, 5)
  for k in ['total_edges', 'path_len', 'success', 'n_events', 'n_repair_ok']:
    assert mf_t[k] == ar[k]
    assert mf_f[k] == gd5[k]
  assert mf_t['mf_attempt'] == 1 and mf_f['mf_attempt'] == 0
  with pytest.raises(AssertionError):
    run_policy('MF_OBS_DSTAR', gm, s, g, ev, 3, mf_choices=CH, mf_ctx=dict(size=50, R=3, family='random'))
  assert MF_CONTEXT['MF_OBS_DSTAR'] == ('size', 'R')


def test_policy_order_is_deterministic_permutation():
  import run_closed_loop as rc
  pols = ['A', 'B', 'C', 'D', 'E']
  assert rc.policy_order(pols, None, 7) == pols
  o1 = rc.policy_order(pols, 11, 7); o2 = rc.policy_order(pols, 11, 7)
  assert o1 == o2 and sorted(o1) == pols
  assert any(rc.policy_order(pols, 11, i) != pols for i in range(10))


def test_mf_context_only_allowed_fields():
  import run_closed_loop as rc
  cfg = dict(size=100, R=5, family='bg512', map_type='bg512', blockage='wall', seed=1)
  assert set(rc.mf_context('MF_OBS_DSTAR', cfg)) == {'size', 'R'}
  assert set(rc.mf_context('MF_OBS_FAM_DSTAR', cfg)) == {'size', 'R', 'family'}


def test_manifest_scenario_is_deterministic(tmp_path):
  p = os.path.join(BASE, 'data', 'movingai', 'room', '64room_000.map')
  if not os.path.exists(p):
    pytest.skip('maps not downloaded')
  a = scenarios_v2.build('x', 50, 0.0, 'wall', 12345, map_file=p)
  b = scenarios_v2.build('x', 50, 0.0, 'wall', 12345, map_file=p)
  c = scenarios_v2.build('x', 50, 0.0, 'point', 12345, map_file=p)
  assert np.array_equal(a[0].grid, b[0].grid) and a[1:3] == b[1:3]
  assert np.array_equal(a[0].grid, c[0].grid) and a[1:3] == c[1:3]       # crop and start/goal shared by blockages
  assert a[4]['map_name'] == '64room_000.map'


def test_default_build_unchanged_by_map_file_option():
  a = scenarios_v2.build('rooms', 50, 0.05, 'barrier', 4)
  b = scenarios_v2.build('rooms', 50, 0.05, 'barrier', 4, map_file=None)
  assert np.array_equal(a[0].grid, b[0].grid) and a[1:4] == b[1:4]


def test_split_external_in_manifest(tmp_path):
  import pandas as pd
  import run_events
  rows = [dict(group='G', family='random', map_type='random', map_file='', source_id='x', size=50, density=0.05,
               seed=1000, R=3, blockage='wall', split='external', map_sha256_grid='', episode_key='k1')]
  f = tmp_path / 'm.csv'; pd.DataFrame(rows).to_csv(f, index=False)
  c = run_events.load_manifest(str(f))
  assert c[0]['split'] == 'external' and run_events.cfg_split(c[0]) == 'external'
  assert run_events.split_of(1000) == 'train'                    # why the explicit label is needed


def test_order_per_rep_default_unchanged_and_reps_differ():
  import numpy as np
  from run_closed_loop import policy_order
  P = [f'P{i}' for i in range(15)]
  for idx in range(20):
    rng = np.random.default_rng([20261219, idx])           # the frozen E1 order
    assert policy_order(P, 20261219, idx) == [P[i] for i in rng.permutation(15)]
    assert policy_order(P, 20261219, idx, 0) == policy_order(P, 20261219, idx)
    reps = [tuple(policy_order(P, 20261219, idx, r)) for r in range(3)]
    assert len(set(reps)) == 3                              # every repetition has its own order
    assert reps == [tuple(policy_order(P, 20261219, idx, r)) for r in range(3)]   # reproducible
    assert all(sorted(r) == sorted(P) for r in reps)
  assert policy_order(P, None, 5, 2) == P                   # no order seed: fixed v3 order
