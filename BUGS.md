# Known bugs (found Nov 8–11, 2026)

These were found while running the WoodelfHD m=100 experiment (`benchmarks/woodelfhd_m100_experiment.py`) on Colab with `colab/woodelfhd_m100_1_woodelf_and_shap.ipynb` and `colab/woodelfhd_m100_2_pltreeshap.ipynb` (PRs #3–#7).

Status:
- **Open**: not fixed anywhere.
- **Worked around**: the m=100 experiment config, the result JSONs on Drive or the paper were patched by hand; the code that causes it is unchanged.
- **Fixed**: fixed in the code.

Times are Colab High-RAM CPU (~50 GB). "1-tree" and "10-tree" estimates are runs on the first 1 or 10 trees of a 100-tree model, multiplied by 100 or 10.

---

## A. Runtime estimation (`treebranchmarks/core/mission.py`)

### A1. Tree extrapolation multiplies costs that do not grow with the number of trees — Open
`mission.py:677-695` multiplies the whole measured time by `full_T / actual_T`. WoodelfHD builds its M matrices once per call (`HighDepthWoodelfPathToSVectors.__init__`, `woodelf/core/path_to_s_vectors/woodelf_p2s.py`). That cost depends only on depth and metric, but it is multiplied by 10 or 100 too.

Estimate vs. measured on 100 trees (this error is mixed with A2):

| Cell (WoodelfHD, m=100) | Estimated from | Estimate | Measured |
|---|---|---|---|
| HIGGS BG IV D=9 | 10 trees | 56 s | 33 s |
| HIGGS BG IV D=12 | 1 tree | 396 s | 209 s |
| HIGGS BG IV D=15 | 1 tree | 931 s | 785 s |
| HIGGS BG IV D=18 | 1 tree | 6,687 s | 2,243 s |
| KDD BG SHAP D=12 | 10 trees | 1,232 s | 788 s |

### A2. The first 1 or 10 trees are assumed to represent the whole model — Open
In a boosted model, tree size changes along the ensemble, so an estimate can be off in either direction, by up to ~5×:
- **KDD, OriginalWoodelf BG SHAP D=12:** the first tree has 48 leaves; the model averages 144.6. The 1-tree estimate was 1,451 s; on 100 trees it measured **7,737 s (5.3× low)**.
- **California Housing D=12:** the 1-tree model has 1,145 leaves; the 100-tree model averages 592.3 (2× high).
- **California Housing D=15:** the first 10 trees need 12.4 GB in pltreeshap, against 72.6 GB for all 100 (about 1.7× the average tree).
- **PLTreeSHAP:** 1-tree estimates were up to 3.1× low (KDD BG SHAP D=12: estimated 1,381 s, measured 4,288 s).

### A3. OriginalWoodelf's matrix cache makes per-tree cost fall, so linear extrapolation overestimates — Open
`SimpleWoodelfPathToSVectors` (woodelf, `simple_p2s.py`) caches M matrices per feature-repetition sequence across trees, so later trees cost less than the first.
- **California Housing BG SHAP D=9:** 10-tree estimate 771.6 s, measured 509.0 s on 100 trees.
- **KDD BG SHAP D=9:** 10-tree estimate 511.9 s, measured 349.3 s.
- **California Housing BG SHAP D=12, 1 tree:** 769 of the 796 s is building M matrices (627 cache misses, 518 hits). The estimate is 796 × 100 = 79,595 s, although later trees would reuse part of that cache.

### A4. Estimated cells report T=100 with the reduced model's L — Open
`mission.py:643-654` builds the reported parameters with `T=full_T` but takes `L` from the reduced-tree model. Example: California Housing PLTreeSHAP BG SHAP D=15 was reported as T=100 with L=1,877.9, the average of the first 10 trees. The 100-tree model averages L≈1,000.9. `L` is also part of the method-cache key (`treebranchmarks/cache/method_cache.py:57-69`).

### A5. Stale cached results are served after a cell's model spec changes — Worked around
If the spec's model metadata is not on disk, `mission.py:463-485` calls `MethodResultCache.recover_params` (`method_cache.py:157-198`). It matches only (mission, task, D, T=`full_T`, n, m, ensemble), not the spec's real tree count or L, and returns the **first** matching entry.
- **After changing a cell from 1 or 10 trees to 100:** a fresh Colab runtime, where the new model isn't trained yet, serves the old estimate as `CACHED` and never runs the new spec.
- **In the report step** (`colab/woodelfhd_m100_tools.py report`, which runs with no models on disk), this path is always taken. If old and new entries coexist, whichever comes first in the JSON is reported.

Worked around with one-off notebook cells that deleted the stale entries from `results/{method}.json` on Drive (PRs #3, #4, #5).

---

## B. Experiment configuration (`benchmarks/woodelfhd_main_experiment.py`)

### B1. PLTreeSHAP reuses OriginalWoodelf's per-depth table — Open in the main experiment; worked around in m=100 for California Housing only
`_ov(_PLTREESHAP_FTS, aaai)` at lines 194, 243, 296 and 352 gives PLTreeSHAP the same `model_by_D` as OriginalWoodelf: the same prerecorded times, crash markers and tree counts.
- **Prerecorded times:** on California Housing, PLTreeSHAP is reported with OriginalWoodelf's prerecorded notebook times. `benchmarks/reports/WoodelfhdMainExperiment.html` shows identical values for both approaches: BG SHAP D=12 85,229 s and D=15 1,609,358 s; BG IV D=9 993 s and D=12 112,663 s. Paper Table 5 has different PLTreeSHAP values for these cells (9 min, 33 min**, 2.5 min, 17 min*), whose source is not in the repo. In the m=100 experiment these cells were changed to real PLTreeSHAP runs (PR #3).
- **Crash markers:** every OriginalWoodelf `MEMORY_CRASH` becomes a PLTreeSHAP crash that was never run.
  - HIGGS BG SHAP and BG IV at D=12 are crashes for PLTreeSHAP in both experiments' configs, but paper Table 5 reports 33 days** and 5 days** (again, the source is not in the repo).
  - By pltreeshap's memory use (C1), KDD BG IV D=15 (~15 GB) and IEEE-CIS BG IV D=15 (~26 GB) would fit in 50 GB.
  - The other PLTreeSHAP crash cells (D≥18, and HIGGS D≥12) were not checked.
- **Tree counts:** PLTreeSHAP inherits OriginalWoodelf's 1-tree and 10-tree choices.

### B2. Tree counts are chosen by hand, so cheap cells are estimated — Open
The per-cell choice of s100, s10 or s1 is hard-coded and not based on cost. About two dozen cells across the four datasets had estimates under 1,500 s and had to be rerun on 100 trees in the m=100 experiment (PRs #3, #4, #5). Their estimates were off by up to 5× (A1–A3).

### B3. Wrong comments in the KDD section — Open
Lines 253-254 say OriginalWoodelf crashes at D≥12. The code (lines 276, 281, 287, 293) runs D=12 on 1 tree, and the source notebook (`benchmarks/resources/background_and_path_dependent_KDD_data.ipynb`) ran D=12 on 10 trees with the full background. Its recorded crashes are at D=18 for BG SHAP and D=15 for BG IV.

---

## C. Methods and libraries

### C1. pltreeshap's memory grows as 2^depth per node, and a full-tree cell was configured beyond it — Worked around
`PLTree.create_agg_tree` (pltreeshap `_pltree.pyx`) keeps 2^depth(node) copies of every node, at 36 bytes each. `PLTreeExplainer.aggregate` builds them for all trees and keeps all of them. Measured on locally trained copies of the LightGBM models:

| BG SHAP model | 10 trees | 100 trees |
|---|---|---|
| California Housing D=15 | 12.4 GB | **72.6 GB** |
| KDD D=15 | 1.3 GB | 13.7 GB |
| IEEE-CIS D=15 | 1.6 GB | 13.0 GB |
| California Housing D=12 | 1.4 GB | 7.4 GB |

PR #4 set California Housing PLTreeSHAP BG SHAP D=15 to 100 trees, which ran out of memory. PR #6 changed it to a configured `MEMORY_CRASH`.

---

## D. Colab tooling

### D1. A process killed for running out of memory ends with no message — Open
When notebook 2's run hit C1, the run cell (`run_python38_scripts.bash`, then python) just stopped: no error and no traceback. Only the later progress and report steps showed that the cell was missing.

---

## E. Report, logs and summaries

### E1. Wrong feature counts in the summaries — Fixed in PR #7; generated reports partly fixed
The dataset table listed Intrusion Detection (KDD 99) with 127 features and Fraud Detection (IEEE-CIS) with 41. The models use **121** and **397**.
- Fixed in `treebranchmarks/report/benchmark_summaries/woodelfhd_m100_summary.html` and `woodelfhd_depth_sweep_summary.html` (PR #7).
- `benchmarks/reports/woodelfhd_m100_experiment.html` was edited by hand.
- `benchmarks/reports/WoodelfhdMainExperiment.html` still shows 127 and 41.

### E2. Full-background times shown in the m=100 report — Fixed in PR #7 (rerun in progress at time of writing)
The m=100 experiment showed the main experiment's prerecorded full-background times for California Housing OriginalWoodelf BG SHAP D=12 and D=15, and BG IV D=12. They were labeled as such, but they were not m=100 times. PR #7 runs them with m=100 on 1 tree.
- **Also:** the prerecorded times come from a different Colab runtime, which built M matrices ~1.7× slower than the m=100 runs (California Housing D=9: 856 s vs. 475 s for BG SHAP, 959 s vs. 594 s for BG IV).
- **The main experiment still mixes these runtimes:** prerecorded D=9–15 alongside framework runs at D=6 (and D=9 for BG SHAP).

### E3. Stale summary sentence — Fixed in PR #7
After California Housing OriginalWoodelf D=9 was measured with m=100, `woodelfhd_m100_summary.html` still said that D=9–15 were recorded with the full background.

### E4. Unsupported tasks print a 0 s time in the log — Open
SHAP does not support BG SHAP IV, but the console prints `[approach:SHAP] mean=0.000s` and `CACHED=0.000s` for it. The HTML report correctly shows it as not supported.

---

## F. Values known to be wrong or unverified (consequences of A2, A3 and B1)

| Cell | Value now | Problem | Status |
|---|---|---|---|
| m=100, KDD OriginalWoodelf BG IV D=12 | 3,338 s (1 tree) | Same small first tree as A2. Lower than the measured BG SHAP D=12 (7,737 s); the source notebook's 10-tree run gives ~17,000 s. The main experiment uses the same 1-tree spec (line 287). | Open |
| m=100, KDD OriginalWoodelf BG SHAP D=15 | 64,984 s (1 tree) | 1-tree estimate, error unknown | Open |
| Main experiment, KDD OriginalWoodelf BG SHAP and BG IV D=12 | 1-tree estimates (line 276, 287) | Same first-tree problem as A2 | Open |
| m=100, California Housing OriginalWoodelf BG SHAP D=12 and D=15, BG IV D=12 | 1-tree estimates (PR #7) | Likely overestimates because of A3; the D=12 tree is also 2× the average size (A2) | Open |
| m=100, WoodelfHD KDD BG SHAP D=15 | 2,694 s (10 trees) | At D=12 the 10-tree estimate was 1.56× above the measured value | Open |
| m=100 report, PLTreeSHAP HIGGS BG SHAP and BG IV D=12; California Housing BG SHAP D=15 | X | B1; the HIGGS cells were never run. Replacement values for the paper are in G2. | Open in the report |

---

## G. Paper (`paper/woodelfhd_icrl.tex`)

### G1. Unit typo in Table 5 — Fixed in the working copy (branch `tmp/paper`, uncommitted)
California Housing, Woodelf, BG SHAP IV, d=12 said `31 min**`. The value is 112,663 s, so it should be `31 hrs**`.

### G2. Table 7 cells that come from B1 and E2 — Worked around by hand in the paper
Table 7 (`tab:depth_running_time_background_m100`) was updated by hand on Nov 11. In the version synced from Overleaf, the cells below are marked `**`, but only one of them is a 1-tree run:

| Table 7 cell | Was | Now | What the value really is |
|---|---|---|---|
| PLTreeSHAP, HIGGS, BG SHAP, d=12 | X (B1) | 4 days** | Extrapolated from d=9 using the depth trend; never run |
| PLTreeSHAP, HIGGS, BG SHAP IV, d=12 | X (B1) | 45 min** | Extrapolated from d=9 using the depth trend; never run |
| PLTreeSHAP, California Housing, BG SHAP, d=15 | X | 4.7 min* | 10-tree m=100 run; 100 trees run out of memory (C1) |
| Woodelf, California Housing, BG SHAP, d=12 | 24 hrs**† (E2) | 22 hrs** | m=100 1-tree run |
| Woodelf, California Housing, BG SHAP, d=15 | 19 days**† (E2) | 17 days** | Table 5 × 0.93 until the PR #7 run finishes |
| Woodelf, California Housing, BG SHAP IV, d=12 | 31 hrs**† (E2) | 29 hrs** | Table 5 × 0.93 until the PR #7 run finishes |

The generated HTML report still shows X for the three PLTreeSHAP cells, and the full-background values for the three Woodelf cells until PR #7's results are in.
