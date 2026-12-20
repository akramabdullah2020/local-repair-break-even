"""Closed-loop validation (v3 protocol, section 6): every policy executes its OWN path.

The paired event-level protocol (src/event_eval.py) drives the robot with a neutral executor that always
follows the optimal path, so every strategy is evaluated on the same state. Here each policy replans and
moves on its own; blockages still appear by the fixed proximity rule of the scenario ('near'/'dist'),
which does not adapt to the policy.

Per episode and policy we record: goal reached, collision, incomplete (max_steps), waits, executed path
length, number of blocking events, D* Lite calls and re-initialisations, total planning work in edge
evaluations (everything after the initial plan, including D* Lite's updates at every map change) and the
response time of every blocking event (everything from detection to the new path).
"""
import time

from src.environment import PerceptionWindow
from src.planners.a_star import AStarPlanner, octile_distance
from src.planners.d_star_lite import DStarLite
from src.planners.risk_adaptive_planner import RiskAdaptivePlanner
from src.validation import check_move, check_path

POLICIES = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'PRED_DSTAR',
            'PREDTAU_DSTAR', 'PREDGEN_DSTAR', 'K_DSTAR', 'A_DSTAR', 'OCU_DSTAR']
NEEDS_PREDICTOR = {'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR'}
# Phase C+ E2 table policies (scripts/fit_cplus.py): one decision per episode, repair-first (as AR_DSTAR) or D* Lite
# at every event (as G_DSTAR). The runner passes only the context each rule may use (MF_CONTEXT).
MF_POLICIES = ['MF_OBS_DSTAR', 'MF_OBS_FAM_DSTAR', 'MF_CELL_DSTAR']
MF_CONTEXT = {'MF_OBS_DSTAR': ('size', 'R'), 'MF_OBS_FAM_DSTAR': ('size', 'R', 'family'),
              'MF_CELL_DSTAR': ('size', 'R', 'map_type', 'blockage')}
OPERATIONAL = ['G_ASTAR', 'G_DSTAR', 'AR_DSTAR', 'ARU_DSTAR', 'PRED_DSTAR', 'PREDTAU_DSTAR', 'PREDGEN_DSTAR',
               'K_DSTAR', 'A_DSTAR', 'MF_OBS_DSTAR']
REFERENCES = ['ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'OCU_DSTAR', 'MF_CELL_DSTAR']
SENSITIVITY = ['MF_OBS_FAM_DSTAR']


def _features(rp, path, changed, known, pos, R, goal):
  """The predictor's cheap features (identical definitions to src/event_eval.py)."""
  from src.event_eval import _splice_in_window, _window_free_frac
  risk, ratio, prox, bottle = rp.compute_risk(path, changed, known, R)
  inv = rp.invalid_indices(path, known)
  return dict(risk=risk, risk_ratio=ratio, risk_prox=prox, risk_bottle=bottle, n_invalid=len(inv),
              first_invalid=inv[0] if inv else -1, invalid_span=(inv[-1] - inv[0]) if inv else 0,
              splice_in_window=_splice_in_window(path, inv[-1], pos, R, known) if inv else 0,
              window_free=_window_free_frac(known, pos, R), R=R,
              n_changed=len(changed), n_blocked_changed=sum(1 for _, v in changed if v == 1),
              dist_to_goal=octile_distance(pos, goal))


def run_policy(policy, true_map, start, goal, events, R, predictor=None, budget_mult=4,
               adapt_scales=(1, 2, 4), max_steps=None, record_events=True, mem_probe=None, mf_choices=None,
               mf_ctx=None):
  """mem_probe: optional callable invoked once just before returning, while the planners (and the D* Lite
  state retained for the whole episode) are still alive; its return value is stored as 'mem_end'.
  mf_choices / mf_ctx: C+ table policies only (choices_e2.json and the allowed context, see MF_CONTEXT)."""
  pc = time.perf_counter
  mf_attempt = None; mf_ms = 0.0
  if policy in MF_POLICIES:
    from src.mf_rules import decide
    allowed = MF_CONTEXT[policy]
    assert set(mf_ctx) == set(allowed), f'{policy} may only use {allowed}, got {sorted(mf_ctx)}'
    t_mf = pc(); mf_attempt = bool(decide(mf_choices, policy, mf_ctx)); mf_ms = (pc() - t_mf) * 1000.0
  true_map = true_map.clone()
  events = [dict(e) for e in events]
  known = true_map.clone()
  win = PerceptionWindow(radius=R)
  win.update_belief(start, true_map, known)
  astar = AStarPlanner()
  path, _, _ = astar.plan(known, start, goal)
  if not path:
    return None, []
  size = max(true_map.width, true_map.height)
  uses_dstar = policy != 'G_ASTAR'
  d = None
  if uses_dstar:
    d = DStarLite(known, start, goal); d.plan()
  base = [d.edge_evals if d else 0]               # D* Lite work before the current instance's counting start
  d_spent = 0                                     # charged work of D* instances discarded by a re-init
  repU = RiskAdaptivePlanner(bounded_repair=False); repB = RiskAdaptivePlanner(bounded_repair=True)
  other_edges = 0                                 # A* / repair work (8 per expansion)
  max_steps = max_steps or 6 * size
  pos = start; step = 0; success = 0; collision = 0; waits = 0; plen = 0.0
  n_events = 0; n_dcalls = 0; reinit = 0; n_repair_ok = 0; ev_rows = []
  total_ms = 0.0

  def dtot():
    return (d.edge_evals - base[0] + d_spent) if d else 0

  def d_plan():
    nonlocal d, d_spent, reinit, n_dcalls
    n_dcalls += 1
    d.start = pos
    p, _, _ = d.plan()
    if not p:                                     # no path from the incremental search: re-initialise
      d_spent += d.edge_evals - base[0]
      d = DStarLite(known, pos, goal); base[0] = 0
      p, _, _ = d.plan(); reinit += 1             # the new instance's first search is charged
    return p

  while step < max_steps and pos != goal:
    step += 1
    for e in events:
      if e.get('done') or max(abs(pos[0] - e['near'][0]), abs(pos[1] - e['near'][1])) > e['dist']:
        continue
      e['done'] = True
      for c in e.get('add', []):
        if c != pos:
          true_map.set_cell(*c, 1)
      for c in e.get('open_alternative', []):
        true_map.set_cell(*c, 0)
    changed = win.update_belief(pos, true_map, known)
    if changed:
      t = pc()
      e_d0 = dtot(); o0 = other_edges
      if uses_dstar:
        d.start = pos; d.on_map_changed(changed)
      blocked = not check_path(known, path)[0]
      action = None
      if blocked:
        n_events += 1
        newp = None
        if policy == 'G_ASTAR':
          newp, n, _ = astar.plan(known, pos, goal); other_edges += 8 * n; action = 'astar'
        elif policy == 'G_DSTAR' or mf_attempt is False:
          newp = d_plan(); action = 'dstar'
        else:
          tag, kw, charge_fail, attempt = 'B', {}, True, True
          if policy in ('ARU_DSTAR', 'ORACLE_U_DSTAR', 'OCU_DSTAR'):
            tag = 'U'
          elif policy == 'K_DSTAR':
            tag = 'U'; kw = dict(max_expansions=budget_mult * (2 * R + 1) ** 2)
          if policy in ('ORACLE_DSTAR', 'ORACLE_U_DSTAR', 'OCU_DSTAR'):
            charge_fail = False                   # oracles know a repair will fail and skip it
          if policy in NEEDS_PREDICTOR:
            f = _features(repB, path, changed, known, pos, R, goal)
            p = float(predictor.p_fail_row(f, size))
            if policy == 'PRED_DSTAR':
              attempt = predictor.decide_repair_analytic_row(f, size, p)
            elif policy == 'PREDTAU_DSTAR':
              attempt = p < predictor.tau
            else:
              attempt = predictor.decide_repair_gen_row(f, size, p)
          pL = None
          if attempt:
            if policy == 'A_DSTAR':
              nA = 0
              for sc in adapt_scales:
                pL, n, _ = repB.try_local_repair(pos, path, known, R, search_radius=sc * R); nA += n
                if pL is not None:
                  break
            else:
              pL, nA, _ = (repU if tag == 'U' else repB).try_local_repair(pos, path, known, R, **kw)
            if pL is not None or charge_fail:
              other_edges += 8 * nA
          if pL is not None and policy == 'OCU_DSTAR':
            c = d.clone(); c.start = pos; e0 = c.edge_evals; pc_, _, _ = c.plan()
            if pc_ and c.edge_evals - e0 < 8 * nA:  # D* Lite cheaper now: adopt the clone, drop repair
              other_edges -= 8 * nA; d = c; newp = pc_; n_dcalls += 1; action = 'dstar'
            # otherwise the clone is discarded: the trial call is oracle knowledge and is not charged
          if newp is None and pL is not None:
            newp = pL; n_repair_ok += 1; action = 'repair'
          elif newp is None:
            newp = d_plan(); action = 'dstar'
        if newp:
          path = newp
      dt = (pc() - t) * 1000.0
      total_ms += dt
      if blocked and record_events:
        ev_rows.append(dict(step=step, action=action, ms=dt, edges=dtot() - e_d0 + other_edges - o0))
    # ---- move along the policy's own path
    if len(path) > 1:
      nxt = path[1]
      if check_move(known, pos, nxt) is not None:
        waits += 1; continue
      path = path[1:]
    else:
      nxt = path[0]
    if check_move(true_map, pos, nxt) is not None:
      collision = 1; break
    plen += octile_distance(pos, nxt)
    pos = nxt
    if pos == goal:
      success = 1
  d_total = dtot()
  mem_end = mem_probe() if mem_probe else None
  ms = [r['ms'] for r in ev_rows]
  out = dict(policy=policy, success=success, collision=collision, incomplete=int(not success and not collision),
             steps=step, waits=waits, path_len=plen, n_events=n_events, n_dstar_calls=n_dcalls, reinit=reinit,
             n_repair_ok=n_repair_ok, dstar_edges=d_total, other_edges=other_edges,
             total_edges=d_total + other_edges, total_ms=total_ms + mf_ms,
             event_ms_max=max(ms) if ms else float('nan'))
  if mem_probe:
    out['mem_end'] = mem_end
  if mf_attempt is not None:
    out['mf_attempt'] = int(mf_attempt)
  return out, ev_rows
