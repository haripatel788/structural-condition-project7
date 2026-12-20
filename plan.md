# Project 7 — Cross-Repo Audit & Execution Plan

> **Status:** Audit complete across all 5 repositories (`structural-condition-project7`, `MixerCSeg`, `MedCausalX`, `StructuralVCR`, `StructuralPrognosis`).  
> **Purpose:** Catalog every bug, cross-repo miscue, stale script, schema mismatch, and structural-engineering gap found in the codebase so we can review and execute fixes systematically.

---

## Priority Overview

| Priority | Repo | Issue Summary | Impact |
| :--- | :--- | :--- | :--- |
| **P0 (Critical Miscue)** | `MixerCSeg` | `test.py` still calls `analyze_damage()` instead of `analyze_damage_structural()`, and lacks `--physical_scale_mm_per_pixel` / `--member_axis_deg` CLI flags | GPU runs never emit crack types, crack widths, graph features, or multifractal cues |
| **P0 (Logic Bug)** | `StructuralVCR` | `normalize_mechanism('mixed_flexural_shear')` silently returns `'shear'` due to dict order in `MECHANISM_ALIASES` | Mixed flexural-shear walls lose flexural checks |
| **P0 (Crash Bug)** | `StructuralPrognosis` | `forecast()` divides by `sxx` with no `sxx <= 0` guard (unlike `physics_forecast()`) | `ZeroDivisionError` on degenerate timestamps |
| **P1 (Schema Drift)** | `StructuralVCR`, `StructuralPrognosis`, `MedCausalX` | Three diverged copies of `damage_schema.py` / `structural_evidence.py` | New structural fields (`crack_profile`, `width_metrics`, `graph_features`, `multifractal_features`, `stiffness_proxy`) are not uniformly validated (e.g., `NaN` inside `StructuralVCR`) |
| **P1 (Pipeline Gap)** | `structural-condition-project7` | No bridge script converts `MixerCSeg` + `MedCausalX` outputs into `StructuralVCR` / `StructuralPrognosis` manifests | Lab assistants must hand-build nested JSON manifests |
| **P1 (Stale Scripts)** | `MedCausalX` | `scripts/run_full_pipeline.sh` calls nonexistent `configs/sft_config.yaml`, `scripts/collect_errors.py`, `train_dpo.py`, `train_grpo.py` | Training pipeline script fails immediately if invoked |
| **P2 (Benchmark Drift)** | `structural-condition-project7` | `run_cpu_benchmarks.py` hardcodes Dec 6 test counts (`126 -> 145`) and only charts `% coverage` OLS/Exp & LEFM | Out of date (154+ tests now) and omits Stage-2 RCSW metrics |
| **P2 (Math/Naming)** | `StructuralPrognosis` | `generate_scenarios()` in `physics_prognosis.py` uses linear OLS `slope_pp_per_day` instead of exponential rate | Naming/documentation mismatch |
| **P2 (Structural Gap)** | `MedCausalX` / `StructuralVCR` | No lightweight CPU $\lambda_k$ estimator (Bazrafshan et al., 2026) or longitudinal tracking of `graph_entropy` / `D0` / `max_width_mm` | `lambda_k` must be manually supplied; temporal diff ignores crack-type shifts |

---

## Repo-by-Repo Findings & Fix Plan

### 1. Umbrella Repo (`structural-condition-project7`)

#### Issues Found
1. **Missing cross-repo manifest builder (`LAB_HANDOFF.md` Step 4 gap):**
   - `MixerCSeg` exports `damage_reports/*.json` and `manifest.json` (`build_medcausalx_manifest`).
   - `MedCausalX` writes `results.jsonl`.
   - There is **no script** to merge `damage_reports/*.json` + `MedCausalX/results.jsonl` + asset/timestamp metadata into `StructuralVCR` and `StructuralPrognosis` manifests.
2. **Stale `run_cpu_benchmarks.py`:**
   - Lines 86–91 hardcode `'nov30': 8, 'dec06': 11` etc. and line 111 hardcodes `'Total: 126 -> 145 passing CPU tests'`. Current test count is **154** (`15 + 49 + 55 + 35`).
   - Does not benchmark Stage-2 RCSW crack-type separation or FEMA 306 checks.
3. **`LAB_HANDOFF.md` out of sync:**
   - Does not mention `--physical_scale_mm_per_pixel`, `--member_axis_deg`, or Stage-2 RCSW fields.
4. **Pre-existing unstaged deletions in git:**
   - `DRAFT_PAPER.md`, `DRAFT_PAPER_FULL.md`, `DRAFT_PAPER_JOURNAL.md` show `D` in `git status`.

#### Planned Fixes
- **[NEW] `build_downstream_manifests.py`:** CLI helper that takes `damage_reports/`, `MedCausalX/results.jsonl`, and an asset/timestamp metadata JSON/CSV to generate valid `vcr_manifest.json` and `prognosis_manifest.json`.
- **[MODIFY] `run_cpu_benchmarks.py`:** Dynamically count unit tests (or update benchmark JSON/charts) and add a Stage-2 RCSW crack-type / FEMA 306 summary section.
- **[MODIFY] `LAB_HANDOFF.md`:** Document `--physical_scale_mm_per_pixel`, `--member_axis_deg`, and `build_downstream_manifests.py`.
- **Git cleanup:** Confirm whether to restore (`git checkout --`) or commit removal of `DRAFT_PAPER*.md`.

---

### 2. `MixerCSeg/`

#### Issues Found
1. **`test.py` (`save_damage_report`, lines 61–75) ignores `crack_topology.py`:**
   - Calls `analyze_damage(scores, threshold)` instead of `analyze_damage_structural(...)`.
   - Hardcodes `'physical_scale_mm_per_pixel': None` and has no CLI args for `--physical_scale_mm_per_pixel` or `--member_axis_deg`.
   - Omits `'nde_measurements': None` and new structural blocks (`crack_profile`, `width_metrics`, `graph_features`, `multifractal_features`).
2. **`run_research.sh`:**
   - Only passes positional args `DATASET CHECKPOINT RESULTS [DEVICE] [MAX_SAMPLES]` — cannot pass scale or member axis cleanly.
3. **Missing unit tests for `test.py` helpers:**
   - `normalize_mask()` and `save_damage_report()` have no unit tests (CPU-testable without CUDA).
4. **`RESEARCH.md`:**
   - Still states *"8 synthetic-mask unit tests passed"* (there are now 15) and doesn't mention `crack_topology.py`.

#### Planned Fixes
- **[MODIFY] `MixerCSeg/test.py`:**
  - Add `--physical_scale_mm_per_pixel` (optional `float`, default `None`) and `--member_axis_deg` (optional `float`, default `90.0`).
  - Call `analyze_damage_structural(scores, threshold, physical_scale_mm_per_pixel=..., member_axis_deg=...)` inside `save_damage_report()` and emit `crack_profile`, `width_metrics`, `graph_features`, `multifractal_features`, `physical_scale_mm_per_pixel`, and `nde_measurements: None`.
- **[MODIFY] `MixerCSeg/run_research.sh`:** Allow optional trailing env vars or flags (`SCALE_MM_PX`, `MEMBER_AXIS_DEG`) without breaking existing 3–5 positional arg calls.
- **[NEW] `MixerCSeg/tests/test_report_export.py`:** Test `normalize_mask` and `save_damage_report` CPU logic (mocking out CUDA).
- **[MODIFY] `MixerCSeg/RESEARCH.md`:** Update test count and document the structural descriptor fields.

---

### 3. `MedCausalX/`

#### Issues Found
1. **Stale/broken `scripts/run_full_pipeline.sh`:**
   - References `./configs/sft_config.yaml`, `configs/dpo_config.yaml`, `configs/grpo_config.yaml`, `scripts/collect_errors.py`, `scripts/train_dpo.py`, `scripts/train_grpo.py` — none of which exist in those paths (actual scripts are `train_sft.py`, `train_off_policy.py`, `train_on_policy.py`).
2. **`scripts/run_structural.py` robustness:**
   - Creates `a.output` and `provenance.json` **before** `load_structural_model()` succeeds (lines 42–44). If model loading fails (e.g., CUDA OOM or HF network error), re-running fails with `FileExistsError`.
   - Does not expose `--query` on the CLI even though `run_structural_inference()` supports `query`.
   - `row['image']` resolution (`a.manifest.parent / row['image']`) works for relative-to-manifest and absolute paths, but error messages don't print *which* `image_id` or path failed on line 36.
3. **`research/structural_evidence.py` list validation:**
   - `_validate_mapping` allows `str` or finite numbers in lists, which rejects structured lists like `top_drivers: [{"feature": "avg_degree", "impact": -0.17}]` if a SHAP summary dict list is passed.
4. **Missing $\lambda_k$ / mechanism-transition heuristic helper:**
   - No CPU module estimates `stiffness_proxy` (`lambda_k`) or flags mechanism transitions from `graph_features` + `rcsw_design_params` before prompting Qwen2.5-VL.
5. **`RESEARCH.md`:** Still cites `44 unit tests` (now `49`).

#### Planned Fixes
- **[MODIFY] `MedCausalX/scripts/run_structural.py`:**
  - Load the model (`load_structural_model`) *before* `a.output.mkdir(...)` so failed loads don't leave broken output folders.
  - Add `--query` CLI argument and include the failing `image_id` / path in manifest validation errors.
- **[MODIFY] `MedCausalX/research/structural_evidence.py`:** Allow flat dicts of `(str, number, bool)` inside list fields (e.g., SHAP `top_drivers` entries) while still rejecting `NaN`/`Inf`.
- **[MODIFY] `MedCausalX/scripts/run_full_pipeline.sh`:** Either update script names/configs to match actual files (`train_sft.py`, `train_off_policy.py`, `train_on_policy.py`) or mark it clearly as legacy medical-domain reference.
- **[NEW] `MedCausalX/research/rcsw_stiffness.py` (optional / Stage-2 upgrade):** Lightweight baseline estimator + driver explanation helper linking `graph_features` + `rcsw_design_params` (`rho_h`, `rho_v`, `aspect_ratio_hl`) to an advisory `lambda_k` range (clearly labeled as uncalibrated until fitted on the 19-wall RCSW dataset).
- **[MODIFY] `MedCausalX/RESEARCH.md`:** Update test count and document new structural inputs.

---

### 4. `StructuralVCR/`

#### Issues Found
1. **Mechanism normalization bug (`research/mechanics_models.py`, lines 4–24):**
   - `normalize_mechanism('mixed_flexural_shear')` iterates over `MECHANISM_ALIASES` in insertion order (`'shear'` is first) and returns `'shear'`, completely losing `'flexure'`!
2. **Diverged `damage_schema.py` vs. `structural_evidence.py`:**
   - `StructuralVCR/research/damage_schema.py` lacks `nde_measurements` and optional structural fields (`crack_profile`, `width_metrics`, `graph_features`, `multifractal_features`, `rcsw_design_params`, `stiffness_proxy`). `structural_evidence.py` checks only `isinstance(..., dict)` without validating inner `NaN`/infinite numbers.
3. **Longitudinal comparison ignores new crack descriptors (`research/temporal_comparison.py`):**
   - `compare_inspections()` only computes deltas for `coverage_percentage_points`, `crack_pixels`, `connected_regions`, and `dominant_orientation_deg`. It ignores shifts in `flexural_ratio`, `shear_diagonal_ratio`, `max_width_mm`, `graph_entropy`, `avg_degree`, `D0`, and `lambda_k` (which are critical for detecting flexural $\rightarrow$ shear transition over time).
4. **Evidence rules (`research/engineering_rules.py`):**
   - No `mixed_flexural_shear` entry in `RULES`, and doesn't list `calibrated_scale` or `rcsw_design_params`.
5. **`RESEARCH.md`:** Still cites `45` tests (now `55`).

#### Planned Fixes
- **[MODIFY] `StructuralVCR/research/mechanics_models.py`:**
  - Add `'mixed_flexural_shear'` (or `'mixed'`) handling in `normalize_mechanism` and `assess_mechanics_consistency` so a `'mixed_flexural_shear'` hypothesis checks *both* flexural and shear orientation + FEMA 306 RC1A/RC1B bounds instead of dropping flexure!
- **[MODIFY] `StructuralVCR/research/damage_schema.py` & `structural_evidence.py`:**
  - Align `validate_report()` with `MedCausalX/research/structural_evidence.py` so `nde_measurements` and all optional structural mappings reject `NaN`/`Inf` and unsupported types consistently.
- **[MODIFY] `StructuralVCR/research/temporal_comparison.py`:**
  - When `comparable` is `True` and optional structural fields exist in both `previous` and `current`, include `structural_changes` (`delta_shear_diagonal_ratio`, `delta_max_width_mm`, `delta_graph_entropy`, `delta_D0`, `delta_lambda_k`, and `mechanism_shift_flag`).
- **[MODIFY] `StructuralVCR/research/engineering_rules.py`:** Add `'mixed_flexural_shear'` rule set.
- **[MODIFY] `StructuralVCR/tests/`:** Add tests for `'mixed_flexural_shear'`, `NaN` rejection in `structural_evidence`, and longitudinal `structural_changes`.

---

### 5. `StructuralPrognosis/`

#### Issues Found
1. **Division-by-zero crash bug (`research/progression.py`, line 45):**
   - `forecast()` computes `slope = ... / sxx` **without** checking `if sxx <= 0:`. Calling `forecast()` on 3+ inspections with identical timestamps raises `ZeroDivisionError` (unlike `physics_forecast()` which properly returns `degenerate_time_span`).
2. **Stale `damage_schema.py` & `structural_evidence.py`:**
   - Out of sync with `MedCausalX` and `StructuralVCR` (missing `nde_measurements` and optional structural fields).
3. **Confusing `generate_scenarios()` coupling (`research/physics_prognosis.py`, line 63):**
   - Lives in `physics_prognosis.py` right below `physics_forecast()` (exponential), yet multiplies `base_forecast['slope_pp_per_day']` from the **linear OLS** `forecast()`!
4. **Domain alignment gap:**
   - `trajectory()` only tracks `coverage` (`crack_area_percent`) and `regions`, ignoring `lambda_k`, `max_width_mm`, and `graph_entropy`.

#### Planned Fixes
- **[MODIFY] `StructuralPrognosis/research/progression.py`:**
  - Guard `if sxx <= 0:` in `forecast()` to return `status='degenerate_time_span'` cleanly (matching `physics_forecast()`).
  - Optionally surface `lambda_k` and `max_width_mm` in `trajectory()` rows when present on inspections (backward-compatible).
- **[MODIFY] `StructuralPrognosis/research/damage_schema.py` & `structural_evidence.py`:**
  - Sync validation with `MedCausalX` / `StructuralVCR` so enriched Stage-2 RCSW manifests validate across all 4 repos seamlessly.
- **[MODIFY] `StructuralPrognosis/research/physics_prognosis.py` & `README.md`:**
  - Clarify docstring/assumption in `generate_scenarios()` that scenario multipliers apply to the linear OLS rate, and mark the `% coverage` module as an interim baseline pending cyclic $\lambda_k$-vs-drift data.
- **[NEW] `StructuralPrognosis/tests/test_degenerate_timestamps.py`:** Test `sxx <= 0` handling in `forecast()`.

---

## Execution Order (When You're Ready)
1. **Phase 1 — Bug & Schema Sync (`StructuralPrognosis`, `StructuralVCR`, `MedCausalX`):**
   Fix `sxx <= 0`, `mixed_flexural_shear` normalization, and unify `damage_schema.py` / `structural_evidence.py` validation across all repos.
2. **Phase 2 — Real-Image Pipeline Wiring (`MixerCSeg` + `MedCausalX` CLI):**
   Wire `analyze_damage_structural()` + scale/axis flags into `MixerCSeg/test.py` and `run_research.sh`; harden `MedCausalX/scripts/run_structural.py` and clean up `run_full_pipeline.sh`.
3. **Phase 3 — Longitudinal & Umbrella Glue (`StructuralVCR`, `structural-condition-project7`):**
   Add longitudinal `structural_changes` in `temporal_comparison.py`, build `build_downstream_manifests.py`, update `run_cpu_benchmarks.py` and `LAB_HANDOFF.md`, and run all tests.
