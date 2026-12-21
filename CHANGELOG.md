# Changelog

All notable changes to this repository. Versions follow the Zenodo releases under the concept DOI [10.5281/zenodo.24428969](https://doi.org/10.5281/zenodo.24428969).

## [2.0.0] — 2026-12-22

Zenodo DOI [10.5281/zenodo.25507516](https://doi.org/10.5281/zenodo.25507516).

This version supersedes v1.0.1. It adds a new evaluation framework and an external holdout, and it **withdraws or narrows several v1.0.1 claims** (listed below). All earlier result files (`results/v2_*`) are kept unchanged.

### Added

| Area | What is new | Where |
|---|---|---|
| Counterfactual oracles | **OCU**, a myopic oracle: at each successful unbounded repair it takes the cheaper of the repair and a D\* Lite call on a cloned state. **EOU**, an episode-level oracle: it enumerates all accept/replan sequences, capped at 2^6 (v3) or 2^8 (E1) branches. Both are exact only within the decision space {accept a successful unbounded repair, call D\* Lite}, with free failure detection. Gate G4 checks EOU ≤ min(ARU, D\* Lite, OCU) on every covered episode | `src/event_eval.py` |
| Paired and closed-loop evaluation | A closed-loop runner in which every policy drives its own path, reporting path length, success and collisions. Rank agreement with the paired protocol (Kendall τ-b) | `src/closed_loop.py`, `run_closed_loop.py` |
| Map-level split (v3) | Train/test split by source map; 17,472 test episodes in 9 families, with 559 source clusters for the bootstrap | `run_events.py --map-split`, `analyze_v3.py` |
| Budgeted and adaptive repair | K16: a repair budget of 16·(2R+1)² edge evaluations, chosen on the training split. A_DSTAR: an adaptive repair window | `src/policies.py` |
| Observable model-free baselines | MF_OBS: a decision table indexed by map size and perception radius, fitted on v3 training events. MF_CELL is an analytic reference only | `src/mf_rules.py`, `scripts/fit_cplus.py` |
| External holdout E1 | Run once, after the protocol, code, inputs and analysis were fixed by SHA-256. G: new seeds of the generated families (3,840 episodes, 240 clusters). P: new parameter levels of Moving AI generators (1,664 episodes, 26 clusters). N: new map families, bg512, dao and wc3maps512 (3,840 episodes, 60 clusters). S: descriptive only | `results/cplus/e1_*`, `analyze_cplus.py` |
| Hypotheses | H1–H7 (v3, internal). H1-E to H9 (E1), with a confirmatory family (H9), Holm-adjusted secondary families and pre-specified estimates. H9b (run time) | `results/v3_audit`, `results/cplus/e1_analysis` |
| Run time and memory (D-8) | Episode time and event-processing time per policy, and peak traced Python allocations, on a balanced 512-episode E1 subsample | `results/cplus/d8`, `scripts/cplus_d8_*.py` |
| Statistical audits | Phase B audit (v3); E1 audit (Holm recomputation, leave-one-cluster-out, coverage sensitivity); D-8 audit; a v3 interval re-check under corrected clusters | `scripts/phase_b_audit.py`, `scripts/cplus_e1_audit.py`, `scripts/cplus_d8_audit.py`, `scripts/cplus_v3_ci_recheck.py` |
| Fingerprints | SHA-256 of the frozen inputs, code, outputs and the evidence freeze | `results/cplus/*sha256*.json` |
| Tests | From 37 to 60 tests | `tests/` |

### Main results (E1 groups reported separately)

- **OCU gap g₁ = 1 − ΣOCU/ΣARU:**
  - v3: 6.14% [4.79, 7.40].
  - E1: G 4.14% [2.93, 5.63], P 0.74% [0.12, 1.61], N 4.08% [1.95, 6.80].
- **Future value Δ = Σ(OCU − EOU)/ΣARU, on covered episodes only:**
  - G 0.13%, P 0.04%, N 0.27%.
  - Δ < 1% in each group (Holm p = 0.0003).
  - The whole-sample verdict is not settled, because EOU covers about half of the edge work in P and N.
- **Edge work relative to D\* Lite, paired:** K16 0.670 / 0.422 / 0.644 (G / P / N).
- **Edge work relative to D\* Lite, closed loop:**
  - ARU 0.533 / 0.313 / 0.401, with path length 1.071 / 1.026 / 1.086.
  - K16 0.538 / 0.337 / 0.436, with path length 1.071 / 1.026 / 1.075.
- **Window-bounded repair (AR) relative to D\* Lite, closed loop:** 1.018 / 1.231 / 1.372.
- **H9 (confirmatory):** PRED uses more than 1% fewer edges than MF_OBS in G, P and N, in both protocols.
- **H9b (D-8):**
  - Episode time PRED/MF_OBS is 1.005 [0.990, 1.020] in G: no evidence of a difference.
  - PRED is slower by 1.9% in P and 1.1% in N.

### Corrected or withdrawn claims of v1.0.1

| v1.0.1 claim | Status in 2.0.0 | Reason |
|---|---|---|
| "Always try repair, then D\* Lite" coincides with its oracle and is optimal when failure detection is free | **Withdrawn** | The exact oracle OCU is cheaper. The gap is 6.14% on v3 and 0.74–4.14% on E1, with intervals that exclude zero |
| The break-even condition identifies the cheaper strategy in 97.6% / 90.8% of cells | **Narrowed** | This was in-sample agreement. Out of sample (map-level split): 88.9% (vs A\*) and 85.1% (vs D\* Lite). There is no evidence that the generalised condition predicts better than the simple rule or the training-winner table (McNemar p = 1.0 on v3). The condition is kept as an explanation, and the simple rule is a special case of an earlier threshold result (Tewari, arXiv:2611.19663) |
| Perception-bounded repair then D\* Lite costs 1.07× D\* Lite | **Updated** | v3: 1.060 (paired), 1.108 (closed loop). E1 closed loop: G 1.018, P 1.231, N 1.372 |
| "Unbounded repair costs 0.65 (95% CI 0.64–0.66) of D\* Lite, saving 35%" | **Narrowed** | The interval was episode-level. Values are now given per group and per protocol, with source-map cluster intervals (above). Path length is reported with every closed-loop saving |
| The learned predictor recovers about half of the oracle gap | **Withdrawn** | Replaced by H9 (PRED vs an observable model-free table). There is no evidence that PRED beats D\* Lite on new families (N: 0.988 paired, 1.002 closed loop) |
| Median per-event times 0.37 / 0.52 / 6.36 / 14.16 ms | **Replaced** | D-8: episode and event-processing times per policy, with machine and implementation stated |
| "Absolute timings would differ in optimised C++, although the counts would not" | **Narrowed** | Counts are hardware-independent, but their relation to time differs between planners. A\* is faster in median episode time in this implementation despite many more edge evaluations |
| Nine map families as the basis for generalisation | **Narrowed** | v3 is an internal estimate. Generalisation is measured on E1 |
| Composite risk score is uninformative (AUC 0.46) | **Kept** | v3: AUC 0.45 |

### Negative and inconclusive results (reported, not removed)

- The OCU gap does not generalise at its v3 size: it is 0.74% in P.
- Window-bounded repair before D\* Lite costs more than D\* Lite in P and N.
- MF_OBS, fitted on v3, costs more than D\* Lite in P and N (point estimates 1.030–1.088).
- For A_DSTAR vs D\* Lite in N (paired), there is no evidence of a saving (1.012, p = 0.76).
- K16 bounded the work of a repair attempt, but not of a whole event: its largest event was larger than ARU's.
- **ARU vs K16 (closed loop):**
  - ARU uses fewer edges in G and N, with no evidence of a difference in P.
  - ARU paths are slightly longer, notably in N (+1.05%).

### Changed

- **Cluster definition for v3 intervals.** A generated map is shared by every perception radius and blockage type of its tuple. The cluster is therefore (type, size, density, seed), giving 559 clusters, not one per episode. The interval changes are negligible, and no v3 decision changes (`results/cplus/v3_ci_recheck.json`).
- **Large raw tables.** Raw event tables over 10 MB moved to the Zenodo data package.
- **Line endings.** v3 and C+ result files and five frozen code files are stored without line-ending conversion, so their recorded SHA-256 fingerprints verify after checkout.

## [1.0.1] — 2026-11-22

Zenodo DOI [10.5281/zenodo.24429438](https://doi.org/10.5281/zenodo.24429438). Added the Zenodo DOI to README, CITATION.cff and the paper source; clarified the map download notes.

## [1.0.0] — 2026-11-21

Zenodo DOI [10.5281/zenodo.24428970](https://doi.org/10.5281/zenodo.24428970). First release: break-even model, paired event-level evaluation, 24,960 episodes on 9 map families, analysis and raw event tables.
