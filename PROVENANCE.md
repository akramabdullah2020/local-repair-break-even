# Provenance

This file records how each set of results was produced, in time order, together with every deviation from plan. Times are UTC; each value is the `created_utc` (end of run) in the run's `metadata.json`.

## Timeline

| Date | Stage | Output | Notes |
|---|---|---|---|
| 2026-11-21 / 22 | v1.0.0 / v1.0.1 | `results/v2_*` | Published on Zenodo (10.5281/zenodo.24428970, 10.5281/zenodo.24429438). Seed-level train/test split; 16 GB machine |
| 2026-11-27 | Post-release additions | `results/v2_oos`, `results/v2_resources` | Out-of-sample break-even check; run time and memory |
| 2026-12-18 | v3 code pinned | commit 165d1d6 | Map-level split, oracles, closed loop, budgeted and adaptive repair |
| 2026-12-18 00:47 | v3 training events | `results/v3_events/full_train` | 7,488 episodes. From here on: 32 GB machine |
| 2026-12-18 04:06 | v3 test events | `results/v3_events/full_eval` | 17,472 episodes |
| 2026-12-18 04:56 | v3 closed loop | `results/v3_closed_loop` | |
| 2026-12-18 06:57 / 07:28 | v3 memory / timing (D3 sample) | `results/v3_resources/*_d3` | Stratified sample added in the Phase B audit because the first resource samples were not representative |
| 2026-12-18 | Phase B audit | `results/v3_audit` | Source-map intervals and Holm families |
| 2026-12-18 / 19 | Phase C checks | `results/v3_phase_c`, `results/v3_cplus_checks` | Existing v3 data only |
| 2026-12-19 | C+ preparation | `results/v3_cplus_prep`, `results/cplus/prep_*`, `results/cplus/dryrun_v3` | v3 training data only: corrected clusters (559), precision, gates GE2/GE5, episode-oracle cap rule, model-free tables |
| 2026-12-19 19:09 | **Freeze** | `results/cplus/freeze_manifest.json` | SHA-256 of the protocol, code, inputs, gate results and all 88 maps. Kept locally, not a public preregistration. A tar archive of the frozen code and inputs was made at the same time |
| 2026-12-19 | Pre-run verification | `results/cplus/e1_preflight_verify.json` | All recorded hashes matched |
| 2026-12-19 21:22 | E1 paired events | `results/cplus/e1_events` | 9,472 episodes, 36,920 events, 7,138 s |
| 2026-12-19 23:48 | E1 closed loop | `results/cplus/e1_closed_loop` | 9,472 episodes × 15 policies, 8,752 s |
| 2026-12-19 / 20 | E1 analysis, supplement, audit | `results/cplus/e1_analysis`, `results/cplus/e1_audit` | Frozen analysis first, then the supplement and the exploratory audit |
| 2026-12-20 01:09 – 02:07 | D-8 timing (single, replicates) and memory | `results/cplus/d8` | Gated on CPU load ≤ 10% |
| 2026-12-20 | D-8 audit; evidence freeze; v3 interval re-check | `results/cplus/d8_audit`, `results/cplus/evidence_freeze*.json`, `results/cplus/v3_ci_recheck.json` | Existing data only |

## Independence of E1

- **No reuse.**
  - Holdout maps were screened against every map used before: identical grids, containment, thumbnails and location names (`scripts/build_e1_manifest.py`).
  - G seeds 1000–1009 appear in no earlier seed list.
- **No tuning on E1.**
  - The predictor, MF tables, K16 budget and every threshold were fitted on v3 training data before the freeze.
  - No E1 result was used to fit or tune anything afterwards.
- **One run.** Each E1 protocol ran once, and every result is reported, including negative and inconclusive ones.

## Deviations from the frozen plan (all disclosed)

| # | Deviation | When | Effect |
|---|---|---|---|
| 1 | Near-duplicate rule revised (R2): degenerate kappa bug fixed; synthetic maps compared by ≤ 1% differing cells; comparison limited to maps ≥ 200×200 | Before any policy run; geometry outputs only | Map selection only |
| 2 | P group has 26 clusters instead of 40: maze512-1 had no eligible map, and the 10 64room files form only 6 independent clusters | Manifest stage | Lower precision in P |
| 3 | N uses dao instead of da2, by the pre-specified rule (da2 had 8 eligible clusters, fewer than 20) | Manifest stage | None beyond the rule |
| 4 | H3a-E was pre-specified but not implemented in the frozen analysis; it was computed after the run with the frozen v3 functions | After E1 | Reported as a post-run deviation |
| 5 | D-8 sample of 512 episodes instead of 576 (one per family × size × R × blockage cell; S excluded) | Before D-8 | Balanced by family; not representative of E1 shares |
| 6 | D-8 replicates: 128 episodes × 3 runs (median), 384 measured once; policy order re-randomised per replicate | Before D-8 | Disclosed in the D-8 configuration |
| 7 | First D-8 timing attempt aborted by the load gate (CPU 36.5% from a concurrent process on the machine); no results kept; rerun under the same configuration | D-8 | None on results |
| 8 | v3 intervals recomputed with corrected clusters (559) | After E1 | No v3 decision changes (`results/cplus/v3_ci_recheck.json`) |

## Machines and software

- **Machine.** One Windows 10 machine with 8 logical CPUs.
  - RAM was 16 GB for v1.0.x (v2 runs) and 32 GB from v3 onward.
  - Times are not compared across the two configurations.
- **Software.** Python 3.11.7, with the package versions listed in `REPRODUCIBILITY.md`.

## Fingerprints

| File | What it fixes |
|---|---|
| `results/cplus/freeze_manifest.json` | State before E1 |
| `results/cplus/e1_preflight_verify.json` | Its verification immediately before the run |
| `results/cplus/evidence_freeze_sha256.json` | Every file the final evidence rests on (95 files) |
| `results/cplus/evidence_freeze_v2_sha256.json` | Re-analysis files written on 2026-12-20. These are not fingerprints of earlier runs |

No fingerprint was created after the fact for an earlier run.
