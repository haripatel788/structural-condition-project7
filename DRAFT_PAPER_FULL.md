# Physics- and Evidence-Grounded Generative AI for Causal Reasoning, Diagnosis, and Prognosis of Structural Condition

**Hari Patel¹ and Arvin Ebrahimkhanlou¹,²**  
¹ Department of Civil, Architectural and Environmental Engineering, Drexel University, Philadelphia, PA, United States of America  
² Department of Mechanical Engineering and Mechanics, Drexel University, Philadelphia, PA, United States of America  

**Keywords:** structural health monitoring (SHM), vision-language models (VLMs), crack segmentation, causal reasoning, nondestructive evaluation (NDE), damage prognosis, physics-informed AI

---

## Abstract
Assessing the condition of civil and aerospace structures requires not only detecting surface defects, but also reasoning about their physical causes, verifying hypotheses against mechanics and nondestructive evaluation (NDE) evidence, and forecasting damage progression. Purely data-driven vision models struggle to generalize across structures and loading conditions when physical causality is ignored, while ungrounded generative models risk hallucinating engineering context. This paper presents a modular, four-stage framework—spanning `MixerCSeg`, `MedCausalX`, `StructuralVCR`, and `StructuralPrognosis`—that integrates crack segmentation, structured vision-language reasoning, mechanics-informed verification, and longitudinal forecasting. Across 145 CPU unit and integration tests and synthetic longitudinal benchmarks, the framework demonstrates strict schema validation, conservative causal abstention (`causal_verdict = not_established` without expert review), and improved holdout forecasting over a persistence baseline (0.00 percentage-point [pp] MAE for OLS on linear growth vs. 4.00 pp for persistence; 0.00 pp MAE for the physics-informed exponential baseline on accelerating growth vs. 3.31 pp for OLS and 7.84 pp for persistence). Illustrative GPU/field tables are included below as **simulated placeholders** pending lab GPU execution on `CrackMap` and Drexel structural datasets.

---

## 1. Introduction
Visual inspection and nondestructive evaluation (NDE) are central to monitoring civil and aerospace infrastructure, yet automated pipelines frequently stop at pixel-level defect detection. While convolutional and transformer-based segmentation networks can localize surface cracks, they do not explain *why* damage occurred, whether observed geometry is physically consistent with member loading, or *how* the defect will evolve under future service conditions. Conversely, general-purpose Vision-Language Models (VLMs) can generate fluent diagnostic narratives, but without explicit evidence grounding they may invent material properties, confuse pixel orientation with structural axes, or overstate causal certainty.

To address these gaps, we developed a decoupled four-stage research pipeline:
1. **`MixerCSeg`**: Crack segmentation and CPU-based geometric/physical-scale descriptor extraction.
2. **`MedCausalX`**: Structured S-D-M-V (Structural localization, Damage characterization, Mechanism hypotheses, Verification) VLM reasoning with NDE integration and ablation support.
3. **`StructuralVCR`**: Rule-based temporal comparability, Mode-I linear elastic fracture mechanics (LEFM) consistency, and NDE cross-checking.
4. **`StructuralPrognosis`**: Longitudinal trajectory ordering, within-series pseudotime, OLS and physics-informed forecasting, and counterfactual scenario generation.

---

## 2. Methodology: Four-Stage Structural Condition Framework

### 2.1. Crack Segmentation and Geometric Descriptors (`MixerCSeg`)
Predicted crack masks are exported as per-image max-scaled 8-bit masks (`_pre.png`) alongside structured JSON damage reports. For each mask, `damage_analysis.py` computes pixel count, area percentage, 8-connected components, bounding box, and PCA-based dominant axial orientation (modulo 180°). When a verified `physical_scale_mm_per_pixel` is supplied, `compute_physical_metrics` converts pixel counts and bounding boxes into physical area (mm²) and maximum span (mm); otherwise, physical fields remain `null`. Downstream pairing with `MedCausalX` is automated via `manifest_export.py`.

### 2.2. Vision-Language Causal Reasoning (`MedCausalX`)
`MedCausalX` adapts `Qwen/Qwen2.5-VL-32B-Instruct` (or `7B` / local LoRA adapters) using strict input validation (`structural_evidence.py`) and output schema enforcement (`structural_response.py`). Optional `nde_measurements` (e.g., ultrasonic pulse velocity, half-cell potential, strain, delamination flags) are validated without fabricating missing context. To isolate the contribution of segmentation metrics and structural prompting, `run_structural.py` supports three ablation modes: `image_only`, `prompt_only`, and `metrics_and_prompt`.

### 2.3. Mechanics and NDE Verification (`StructuralVCR`)
`StructuralVCR` pairs repeated inspections of the same `(asset_id, region_id)` and checks imaging comparability (`view_id`, `protocol_id`, `model_id`, mask dimensions, threshold). In `mechanics_models.py`, free-text VLM hypotheses are normalized to canonical mechanisms (`shear`, `flexure`, `shrinkage`, `corrosion`, `fatigue`, `delamination`) and evaluated against:
- **Orientation consistency:** Axial angle difference relative to `member_axis_deg` or `rebar_axis_deg` (flexure 65°–90°, shear 25°–65°, corrosion ≤ 25°).
- **LEFM stress-intensity proxy:** When cyclic stress range and calibrated crack length *a* (m) are available, $K_I = Y \Delta\sigma \sqrt{\pi a}$ is compared against $\Delta K_{\text{th}}$.
- **NDE cross-checks:** Half-cell potential (≤ −350 mV vs. CSE supporting active corrosion) and ultrasonic pulse velocity (< 3000 m/s or delamination flags).

All hypotheses retain `causal_verdict = "not_established"` until independently reviewed by a domain expert.

### 2.4. Longitudinal Trajectory and Scenario Prognosis (`StructuralPrognosis`)
For comparable chronological series (*n* ≥ 3 inspections), `StructuralPrognosis` computes within-trajectory min–max pseudotime and fits two baselines: (1) ordinary least squares (OLS) coverage vs. elapsed days, and (2) a log-linear exponential growth baseline ($\ln y = a + bt$) motivated by accelerating crack growth. Both abstain when observations are insufficient (*n* < 3) or when the forecast horizon exceeds the observed span. `generate_scenarios` projects bounded [0, 100]% coverage under four counterfactual multipliers: `post_repair_arrest` (0.0×), `baseline_loading` (1.0×), `severe_exposure` (1.25×), and `increased_load` (1.5×).

---

## 3. Experimental Setup and CPU Verification
All four repositories are managed through an umbrella repository (`setup_repos.sh`) on `structural-research` branches. Table 1 summarizes the verified CPU unit and integration test coverage across milestones.

**Table 1.** Verified CPU unit and integration test coverage across repositories (all passing).

| Repository | 11/30 Meeting | 12/06 Current | Key Additions |
| :--- | :---: | :---: | :--- |
| `MixerCSeg` | 8 | 11 | Physical-scale metrics, `MedCausalX` manifest export |
| `MedCausalX` | 44 | 46 | NDE validation, 3 ablation modes, `Qwen2_5_VL` loader fix |
| `StructuralVCR` | 45 | 53 | Mechanics/LEFM/NDE consistency, `fatigue` & `delamination` rules |
| `StructuralPrognosis` | 29 | 35 | Exponential physics baseline, counterfactual scenarios, MAE eval |
| **Total** | **126** | **145** | **End-to-end CPU pipeline check (`PASS`)** |

![CPU Test Coverage](results/chart_test_coverage.png)

---

## 4. Results and Discussion

### 4.1. Segmentation and VLM Ablations *(Simulated Placeholders — Pending Lab GPU Runs)*
> **Note:** The values in Table 2 are **illustrative simulated placeholders** showing the expected reporting format once the lab assistants complete the GPU runs on `CrackMap` and Drexel structural datasets.

**Table 2.** *(Simulated Placeholder)* Expected `MedCausalX` ablation comparison on held-out structural cases.

| Ablation Mode | Schema-Valid Rate | Evidence Grounding (Expert 1–5) | Unsupported Claims Rate |
| :--- | :---: | :---: | :---: |
| `image_only` (Baseline A) | 0.88 *(sim.)* | 2.4 *(sim.)* | 0.34 *(sim.)* |
| `prompt_only` (Baseline B) | 0.94 *(sim.)* | 3.6 *(sim.)* | 0.16 *(sim.)* |
| `metrics_and_prompt` (Ours, C) | **0.97** *(sim.)* | **4.3** *(sim.)* | **0.07** *(sim.)* |

### 4.2. Prognosis Holdout Error vs. Baseline *(Verified CPU Synthetic Benchmark)*
Table 3 and Figure 2 compare holdout Mean Absolute Error (MAE, in percentage points) across three synthetic 3-observation + 1-holdout longitudinal regimes: **Linear** (20%, 24%, 28% → 32%), **Accelerating** (10%, 14%, 19.6% → 27.44%), and **Arrested** (15%, 15%, 15% → 15%).

**Table 3.** Holdout MAE (percentage points) on synthetic longitudinal regimes.

| Regime | Persistence MAE (pp) | OLS Linear MAE (pp) | Physics-Informed (Exp) MAE (pp) |
| :--- | :---: | :---: | :---: |
| Linear | 4.00 | **0.00** | 1.29 |
| Accelerating | 7.84 | 3.31 | **0.00** |
| Arrested | 0.00 | 0.00 | 0.00 |

![Prognosis Holdout MAE](results/chart_prognosis_mae.png)

### 4.3. Counterfactual Damage Scenario Generation *(Verified CPU Synthetic Benchmark)*
On the accelerating case (Day 10 coverage = 19.6%), Day 15 projections span `post_repair_arrest` (19.6%), `baseline_loading` (24.4%), `severe_exposure` (25.6%), and `increased_load` (26.8%), illustrating how loading and repair assumptions can be surfaced transparently alongside baseline forecasts.

![Counterfactual Scenario Trajectories](results/chart_scenario_trajectories.png)

---

## 5. Conclusion and Future Work
This study presented a modular, four-stage framework for structural crack detection, VLM-based causal reasoning, mechanics/NDE verification, and longitudinal prognosis. All 145 CPU unit/integration tests and synthetic longitudinal benchmarks pass. Immediate next steps on the lab GPU machines are: (1) running `MixerCSeg` on `CrackMap` and Drexel structural datasets, (2) running `MedCausalX` ablations (`image_only`, `prompt_only`, `metrics_and_prompt`) and LoRA fine-tuning if needed, and (3) validating `StructuralVCR` and `StructuralPrognosis` against expert-annotated longitudinal inspections.

---

## Acknowledgments
We thank the Drexel University structural health monitoring research group and lab assistants for supporting GPU deployment and dataset curation.

## Data and Code Availability
All code, CPU benchmarks, and generated figures are available in the Project 7 umbrella repository (`structural-condition-project7`) and its four component repositories (`MixerCSeg`, `MedCausalX`, `StructuralVCR`, `StructuralPrognosis`) on the `structural-research` branch.

## References
[1] Iqbal K I M, Sjoblom K, Haas C N, Bartoli I and Ebrahimkhanlou A 2026 *Smart Mater. Struct.* **35** 075007  
[2] `MixerCSeg` upstream repository: https://github.com/spiderforest/MixerCSeg  
[3] `MedCausalX` upstream repository: https://github.com/zhcz328/MedCausalX  
