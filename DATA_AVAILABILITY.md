# Data availability

## What is where

| Content | Location |
|---|---|
| Source code, tests, analysis and audit scripts | This repository and its Zenodo archive (concept DOI [10.5281/zenodo.24428969](https://doi.org/10.5281/zenodo.24428969)) |
| v1.0.x results (`results/v2_*`) | This repository, unchanged |
| v3 and Phase C+ results: summaries, analysis tables, gates, metadata, episode tables and event tables up to 10 MB | This repository (`results/v3_*`, `results/cplus/`) |
| Raw tables larger than 10 MB (list below) | Zenodo data package of v2.0.0, DOI [10.5281/zenodo.25507516](https://doi.org/10.5281/zenodo.25507516) |
| SHA-256 fingerprints of the evidence | `results/cplus/evidence_freeze_sha256.json`, `results/cplus/evidence_freeze_v2_sha256.json` |
| Moving AI benchmark maps | **Not redistributed**. Download from the original source (below) |

## Raw tables in the Zenodo data package

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `results/cplus/e1_closed_loop/events.csv` | 141,683,169 | 59893c1b340c8609e64edf528e9168ffe91dcd6329982bad15f7650a061e9179 |
| `results/cplus/e1_closed_loop/episodes.csv` | 44,155,152 | 53f12df785fecbbafcbacf92cd81d2c574abce2530f547fc3a10da1903ddf5b6 |
| `results/cplus/e1_events/events.csv` | 36,081,498 | bd9272d7aa7a7f1310d4f816b432790c1a5588ded2bba97f09e705ab4b5a6ad2 |
| `results/v3_events/full_eval/events.csv` | 40,413,822 | 1c28bee2df9a78aca98f9ab73a41dfc053a9dc12a52a707fa12d49e8305a8a7a |
| `results/v3_events/full_train/events.csv` | 14,871,024 | 67c590f531baddc592db12d4c028e0f8c041f5dbdbbfa2b0a2caed2b5fb75f30 |
| `results/v3_closed_loop/events.csv` | 13,142,820 | 55bfaea7e85983e20ef5169c9f6adbb5b0ebe38b1b0d9b14fca4411ae4977e72 |

Unpack the data package at the repository root. The files then sit at the paths above, and every analysis command in `REPRODUCIBILITY.md` runs unchanged. They can also be regenerated with the commands in `REPRODUCIBILITY.md`; edge counts are deterministic.

## Moving AI maps

- **Source:** <https://movingai.com/benchmarks/grids.html>.
- **Citation:** N. R. Sturtevant, "Benchmarks for Grid-Based Pathfinding," *IEEE Transactions on Computational Intelligence and AI in Games*, 4(2):144–148, 2012.

**Terms.**
- The site states that its data are available under the Open Data Commons Attribution License.
- Several map sets come from commercial games. The site notes that explicit permission for redistribution has not been obtained for some sets. Permission to distribute maps for research is acknowledged only for one publisher, without naming the sets.

This repository therefore distributes **no map files**, original or cropped. It contains only:
- map file names;
- SHA-256 hashes of map files and of parsed occupancy grids;
- crop parameters that are re-derived deterministically from the seed.

**Archives used** (place them in `data/movingai/_dl/`):

| Archive | SHA-256 | Used for |
|---|---|---|
| `room-map.zip` | f1442dea9b6f8d828e393ea4db90a12d3d87e535c278aa392a6008e3026d5c86 | room8/16/32 (v1–v3); 64room (E1 P) |
| `maze-map.zip` | c89a11188104953a79bd5ab5020f82f3749cdff3bd2ba04efa7d9c62fe1eefb2 | maze4/8/16 (v1–v3); maze512-2, maze512-32 (E1 P) |
| `street-map.zip` | 588442dee46ae99c4194831baafca2b121fe0b037de7a4c57f142e4fa55e1da8 | street (v1–v3); E1 S |
| `bg512-map.zip` | babe4274380df5a757913ed520b988375a80879aefb43acc875caa2b32d1ed71 | E1 N |
| `dao-map.zip` | 229393af31caaec732e5f4fd923940845ab056e94dadfb96b8afc24da472d3af | E1 N |
| `wc3maps512-map.zip` | 12ef51dea736c0dedfd4fc0a04234751af27c7247cb4ae53e9d0ff467976c17a | E1 N |
| `da2-map.zip` | 76bcbbe7956bcdf6de579bfc1335bc0937365125305b2ada8ec4f20e4befe4e0 | E1 screening only (dao used instead, by the pre-specified rule) |

The archives on the source site may change over time. A different hash means a different map set. `results/cplus/e1_map_audit.csv` and `results/cplus/e1_manifest.json` record the grid hash of every map that was used.

## Not distributed

- **The manuscript.** It will be published separately.
- **The protocol text.** Only its SHA-256 is recorded.
- **Internal review notes.**
- **Local run logs that contain machine details.** Their role is described in `PROVENANCE.md`.
