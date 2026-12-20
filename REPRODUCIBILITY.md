# Reproducibility

This file gives the exact commands behind every result in `results/v3_*` and `results/cplus/`. Commands for the v1.0.x results (`results/v2_*`) are in the v1.0.1 release.

## Environment

| Item | Value used |
|---|---|
| Python | 3.11.7 (CPython, 64-bit) |
| OS | Windows 10 Pro 10.0.19045 |
| Packages | numpy 2.2.6, pandas 2.3.3, scipy 1.16.1, scikit-learn 1.8.0, matplotlib 3.11.2, pytest 9.1.1 (ranges in `requirements.txt`) |
| Machine | 8 logical CPUs. v2 ran with 16 GB RAM; v3, E1 and D-8 with 32 GB RAM |
| Workers | 7 for event and closed-loop runs; 1 for timing runs |

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 60 tests
```

**Determinism.**
- Episode content, events and edge counts are deterministic given the seed, or given the manifest row.
- Wall-clock times and memory are not.
- Each run writes a `metadata.json` with the SHA-256 of the source files, the options and the run time.

## Maps

Moving AI maps are not redistributed (see `DATA_AVAILABILITY.md`).
- `python scripts/download_movingai.py` fetches the room, maze and street archives used since v1.
- The E1 families need four more archives from <https://movingai.com/benchmarks/grids.html>: `bg512-map.zip`, `dao-map.zip`, `wc3maps512-map.zip` and `da2-map.zip`.
  - Put them in `data/movingai/_dl/`.
  - Check their SHA-256 against `DATA_AVAILABILITY.md`.
  - Extract the maps:

```bash
python -I scripts/cplus_extract_maps.py bg512 wc3maps512 da2 dao
```

## v3 internal study (map-level split)

| Step | Command | Time (7 workers) |
|---|---|---|
| Training events | `python run_events.py --extended --map-split --split train --out results/v3_events/full_train` | 4,860 s |
| Fit predictor and choices | `python scripts/fit_v3.py --train results/v3_events/full_train --out results/v3_events` | < 1 min |
| Test events | `python run_events.py --extended --map-split --split eval --predictor results/v3_events/predictor.pkl --out results/v3_events/full_eval` | 11,934 s |
| Closed loop | `python run_closed_loop.py --seeds 3 4 5 6 7 --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --out results/v3_closed_loop` | 2,941 s |
| Timing, D3 sample | `python run_closed_loop.py --stratified-d3 --workers 1 --mode timing --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --out results/v3_resources/timing_d3` | — |
| Memory, D3 sample | `python run_closed_loop.py --stratified-d3 --workers 7 --mode memory --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --out results/v3_resources/memory_d3` | — |
| Analysis | `python analyze_v3.py --train results/v3_events/full_train --eval results/v3_events/full_eval --closed-loop results/v3_closed_loop --timing results/v3_resources/timing --memory results/v3_resources/memory --out results/v3_analysis` | — |
| Audit | `python scripts/phase_b_audit.py --out results/v3_audit` | — |
| Interval re-check (559 clusters) | `python scripts/cplus_v3_ci_recheck.py` | — |

**Clusters.** A generated map is shared by all radii and blockage types of its (type, size, density, seed) tuple, so that tuple is the cluster. Moving AI clusters are source files. v3 therefore has 559 clusters.

## Phase C+ preparation (v3 training data only)

```bash
python scripts/fit_cplus.py                                   # MF_OBS / MF_CELL tables -> results/cplus/choices_e2.json
python scripts/cplus_recluster_v3.py                          # corrected v3 clusters
python run_events.py --extended --map-split --seeds 0 1 2 --workers 7 --eo-cap 8 --out results/cplus/prep_cap8
python run_events.py --extended --map-split --seeds 0 1 2 --workers 7 --out results/cplus/prep_ge2_cap6
python analyze_cplus.py --dry-run-v3 --out results/cplus/dryrun_v3
python scripts/build_e1_manifest.py                           # E1 manifest from map geometry only
```

**Protocol freeze.**
- Before E1, `scripts/cplus_freeze.py` and `scripts/cplus_pin_hashes.py` recorded the SHA-256 of the protocol, code, inputs and maps in `results/cplus/freeze_manifest.json`.
- `scripts/cplus_verify_freeze.py` re-checked them immediately before the run (`results/cplus/e1_preflight_verify.json`).
- The protocol text itself is not part of this repository. Its hash is recorded, so `cplus_verify_freeze.py` reports the protocol files as missing on a fresh clone. Code, input and map hashes can still be checked.

## E1 external holdout

`$P` is the 15-policy list:
`G_ASTAR G_DSTAR AR_DSTAR ARU_DSTAR ORACLE_DSTAR ORACLE_U_DSTAR PRED_DSTAR PREDTAU_DSTAR PREDGEN_DSTAR K_DSTAR A_DSTAR OCU_DSTAR MF_OBS_DSTAR MF_OBS_FAM_DSTAR MF_CELL_DSTAR`

| Step | Command | Time |
|---|---|---|
| Paired events | `python run_events.py --manifest results/cplus/e1_manifest_episodes.csv --extended --map-split --eo-cap 8 --predictor results/v3_events/predictor.pkl --workers 7 --out results/cplus/e1_events` | 7,138 s |
| Closed loop | `python run_closed_loop.py --manifest results/cplus/e1_manifest_episodes.csv --policies $P --predictor results/v3_events/predictor.pkl --choices results/v3_events/choices.json --choices-e2 results/cplus/choices_e2.json --order-seed 20261219 --workers 7 --out results/cplus/e1_closed_loop` | 8,752 s |
| Integrity | `python scripts/cplus_e1_integrity.py --paired results/cplus/e1_events --closed results/cplus/e1_closed_loop` | — |
| Frozen analysis | `python analyze_cplus.py --events results/cplus/e1_events --closed results/cplus/e1_closed_loop --v3-events results/v3_events/full_eval --out results/cplus/e1_analysis` | — |
| Supplement | `python scripts/cplus_e1_supplement.py` | — |
| Audit (exploratory) | `python scripts/cplus_e1_audit.py` | — |

**Statistics.**
- Ratios of sums. Clusters are source maps, resampled within each family.
- B = 10,000 for tests and 2,000 for descriptive intervals; p = (1 + #)/(B + 1).
- Bootstrap seeds are fixed in `analyze_cplus.py`.
- E1 was not used to fit or tune anything.

## D-8 run time and memory

All commands and the frozen configuration are in `results/cplus/d8/d8_config.json`. `results/cplus/d8/run_d8.sh` runs them in order.
- Before each timing stage, the script waits until the 1-minute mean CPU load is ≤ 10%.
- The sample comes from `scripts/cplus_d8_sample.py`: one manifest row per (family, size, R, blockage) cell; 512 episodes.

```bash
python scripts/cplus_d8_analyze.py --root results/cplus/d8
python scripts/cplus_d8_audit.py
```

Timing uses one worker. Results depend on the machine and on Python; only ratios between policies on the same machine are interpreted.

## Verifying files

- `results/cplus/evidence_freeze_sha256.json` lists the SHA-256 of every file that the final evidence rests on.
- v3 and C+ result files, and the frozen code files, are stored without line-ending conversion (`.gitattributes`), so their hashes verify after checkout.
- Files not in Git are listed as such:
  - raw tables over 10 MB, which are in the Zenodo data package;
  - the protocol text and internal reports, which are not distributed.

```bash
python - <<'EOF'
import hashlib, json, os
d = json.load(open('results/cplus/evidence_freeze_sha256.json'))['files']
for group, files in d.items():
    for path, h in files.items():
        state = 'missing' if not os.path.exists(path) else ('ok' if hashlib.sha256(open(path, 'rb').read()).hexdigest() == h else 'MISMATCH')
        print(f'{state:8} {group:20} {path}')
EOF
```
