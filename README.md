# When Does Local Path Repair Pay Off?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24428969.svg)](https://doi.org/10.5281/zenodo.24428969)

Code and data for the study **"When Does Local Path Repair Pay Off? Counterfactual Oracles and Closed-Loop Evaluation for Mobile Robots with Limited Perception"**.

**Author:** Akram A. Abdullah, ORCID [0009-0009-7724-8729](https://orcid.org/0009-0009-7724-8729)

A robot with a limited perception range finds a new obstacle on its planned path. It can repair the blocked segment locally, or replan to the goal: from scratch with A\*, or incrementally with D\* Lite. This repository measures when repair pays off. It does so against exact counterfactual references, under two evaluation protocols, and on an external holdout that was frozen before it was run.

> **Version 2.0.0** (DOI [10.5281/zenodo.25507516](https://doi.org/10.5281/zenodo.25507516)). It supersedes v1.0.1. The v1.0.1 claim that "always repair, then D\* Lite" coincides with its oracle is **withdrawn**. See [CHANGELOG.md](CHANGELOG.md) for all corrected and withdrawn claims.

## Problem and approach

- **Decision space.** At each blocking event the robot either accepts a successful *unbounded* local repair or calls D\* Lite. Repair failure is detected before any cost is charged.
- **Counterfactual oracles** (exact within that decision space):
  - **OCU** (myopic): at each successful repair, chooses the cheaper of the repair and a D\* Lite call made on a cloned state.
  - **EOU** (episode level): enumerates every accept/replan sequence in an episode. It is computed only where the number of successful repairs is at most the cap (v3: 6; E1: 8).
  - Neither oracle bounds policies that act outside this decision space (window-bounded, budgeted or adaptive repair, learned predictors, A\*).
- **Two protocols.**
  - *Paired*: every policy is evaluated on the identical robot state at every event, along a neutral executed path.
  - *Closed loop*: each policy drives its own path. This gives path length, success and collisions.
- **Cost unit.** Edge evaluations during event handling. D\* Lite's deferred bookkeeping is charged in full. The initial search and the cost of the decision itself are excluded. Wall-clock time and memory are measured separately (D-8).
- **Samples.**
  - **v3 (internal):** map-level train/test split; 17,472 test episodes, 9 map families, 559 source clusters.
  - **E1 (external holdout):** run once, after the protocol, the code and the analysis were frozen by SHA-256:
    - G: new seeds of the generated families;
    - P: new parameter levels of Moving AI generators;
    - N: new map families;
    - S: descriptive only.
  - **D-8:** a balanced 512-episode E1 subsample for run time and memory.
- **Statistics.**
  - Ratios of sums, with a cluster bootstrap. Clusters are source maps, resampled within each family.
  - Pre-specified Holm families. Exploratory analyses are labelled as such.

## Contributions

1. **Counterfactual oracles.** Exact myopic (OCU) and episode-level (EOU) oracles within an explicit decision space. "Always repair, then D\* Lite" is not optimal even with free failure detection. The gap depends on the maps.
2. **Paired and closed-loop evaluation with an external holdout.** Conclusions measured on identical states are re-checked when every policy drives its own path, on maps that were never used during development.
3. **Practical feasibility map.** Which repair strategies pay off, and at what cost in path length and run time.
4. **Explanatory break-even analysis.** A history-dependent generalisation explains the errors of the simple break-even rule. The simple rule is a special case of an earlier threshold result (Tewari, arXiv:2611.19663).

## Main results

Edge work is relative to D\* Lite at every event. 95% intervals are cluster-bootstrap intervals. E1 groups are reported separately and never pooled.

| Result | v3 (internal) | E1 G | E1 P | E1 N |
|---|---|---|---|---|
| OCU gap g₁ = 1 − ΣOCU/ΣARU | 6.14% [4.79, 7.40] | 4.14% [2.93, 5.63] | 0.74% [0.12, 1.61] | 4.08% [1.95, 6.80] |
| Future value Δ (EOU vs OCU), covered episodes | — | 0.13% | 0.04% | 0.27% |
| Budgeted repair K16 / D\* Lite, paired | 0.698 [0.653, 0.740] | 0.670 [0.637, 0.703] | 0.422 [0.326, 0.517] | 0.644 [0.601, 0.686] |
| Unbounded repair ARU / D\* Lite, closed loop | — | 0.533 [0.495, 0.574] | 0.313 [0.252, 0.377] | 0.401 [0.361, 0.442] |
| ARU path length / D\* Lite, closed loop | — | 1.071 | 1.026 | 1.086 |
| Window-bounded repair AR / D\* Lite, closed loop | 1.108 | 1.018 | 1.231 | 1.372 |

- **Optimality claim withdrawn.** Even with free failure detection, "always repair, then D\* Lite" is not optimal within the decision space. The gap is 0.7–6.1%, depending on the maps.
- **Future value is small on covered episodes.** Δ < 1% in each E1 group (Holm-adjusted). Coverage is partial in P and N, so the whole-sample verdict is not settled.
- **Do not confine repair to the perception window.**
  - Window-bounded repair costs more than D\* Lite on P and N.
  - Unbounded or budgeted repair costs clearly less, but the closed-loop paths are 2.6–8.6% longer.
  - The budget limits the work of a repair attempt, not of a whole event.
- **Learned predictor.**
  - PRED adds more than 1% over an observable model-free table (confirmatory H9, all three E1 groups).
  - There is no evidence that it beats D\* Lite on new map families (N).
  - In episode time, there is no evidence of a difference from the model-free table on G, and it is about 1–2% slower on P and N.
- **Run time (D-8).**
  - The edge savings of ARU and K16 carry over to D\* Lite-based episode time (−2.3% to −12.8%).
  - A\* replanning is faster in median wall-clock time in this Python implementation. Operation counts and time differ between planners.

All values, their sources and the permitted wording are fixed in the evidence freeze. Fingerprints are in `results/cplus/evidence_freeze_sha256.json`.

## Limitations

- 2-D grids, a static environment after each event, discrete motion, no sensor noise. No ROS 2, Gazebo or Nav2.
- Edge evaluations exclude the initial search and the decision cost. Timings come from Python on a single machine.
- Oracle bounds hold only within the stated decision space. EOU covers only part of the episodes in P and N.
- E1 P has 26 clusters and N has three families. S is descriptive only.
- The protocol freeze is local (SHA-256 records), not a public preregistration.

## Repository layout

```
src/
  environment.py         grid map and square perception window
  planners/              A*, D* Lite, local splice repair (+ risk score)
  validation.py          independent motion validator
  scenarios_v2.py        scenario generator: map families x blockage types
  movingai.py            Moving AI .map reader, cropping, family registry
  event_eval.py          paired event-level evaluation, OCU/OCB and EOU oracles
  closed_loop.py         closed-loop execution of each policy
  policies.py            decision policies, predictor, budgeted and adaptive repair
  mf_rules.py            observable model-free decision tables (MF_OBS, MF_CELL)
run_events.py            paired event-level runs (parallel)
run_closed_loop.py       closed-loop runs; timing and memory modes
analyze_v3.py            v3 analysis (H1-H7)
analyze_cplus.py         frozen E1 analysis (H1-E to H9)
scripts/                 fitting, gates, freeze, audits, D-8, map download/extraction
tests/                   unit, differential, conservation and gate tests
results/v2_*             v1.0.x results (unchanged)
results/v3_*             v3 runs, analysis, audit and resource measurements
results/cplus/           C+ preparation, E1, D-8, audits and fingerprints
```

## Installation and reproduction

Python 3.11 (tested with 3.11.7 on Windows 10).

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # 60 tests
```

Maps: see [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). Moving AI maps are not redistributed.

Full commands for v3, E1 and D-8, with run times, are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). In short:

```bash
# v3 internal study
python run_events.py --extended --map-split --split train --out results/v3_events/full_train
python scripts/fit_v3.py --train results/v3_events/full_train --out results/v3_events
python run_events.py --extended --map-split --split eval --predictor results/v3_events/predictor.pkl --out results/v3_events/full_eval
python run_closed_loop.py --seeds 3 4 5 6 7 --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --out results/v3_closed_loop

# E1 external holdout (frozen manifest)
python run_events.py --manifest results/cplus/e1_manifest_episodes.csv --extended --map-split --eo-cap 8 \
    --predictor results/v3_events/predictor.pkl --workers 7 --out results/cplus/e1_events
python analyze_cplus.py --events results/cplus/e1_events --closed results/cplus/e1_closed_loop \
    --v3-events results/v3_events/full_eval --out results/cplus/e1_analysis
```

Paths are relative to the repository root. Event counts are deterministic given the seed; wall-clock timings are not. Each `metadata.json` records the SHA-256 of the source files used.

**Note on `.pkl` files.** The fitted predictors are Python pickles. Load only the files from this repository or its Zenodo archive.

## Data

- Large raw event tables (> 10 MB) are in the Zenodo data package, not in Git. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).
- How each result was produced, including deviations and an aborted run: [PROVENANCE.md](PROVENANCE.md).
- Moving AI maps: N. R. Sturtevant, "Benchmarks for Grid-Based Pathfinding," *IEEE TCIAIG* 4(2):144–148, 2012.

## Citation

See [CITATION.cff](CITATION.cff). Suggested citation (APA):

> Abdullah, A. A. (2026). *When does local path repair pay off? Counterfactual oracles and closed-loop evaluation for mobile robots with limited perception: Code and data* (Version 2.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25507516

Cite the version DOI to refer to this exact version. The concept DOI [10.5281/zenodo.24428969](https://doi.org/10.5281/zenodo.24428969) always resolves to the latest version. Version-specific DOIs:

- v1.0.0: 10.5281/zenodo.24428970
- v1.0.1: 10.5281/zenodo.24429438
- v2.0.0: 10.5281/zenodo.25507516

## License

Code and result files: MIT, see [LICENSE](LICENSE). Moving AI maps are subject to their own terms and are not included.
