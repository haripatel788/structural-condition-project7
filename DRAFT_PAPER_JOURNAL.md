# Physics- and Evidence-Grounded Generative AI for Causal Reasoning, Diagnosis, and Prognosis of Structural Condition

**Hari Patel¹ and Arvin Ebrahimkhanlou¹,²**  
¹ Department of Civil, Architectural and Environmental Engineering, Drexel University, Philadelphia, PA, United States of America  
² Department of Mechanical Engineering and Mechanics, Drexel University, Philadelphia, PA, United States of America  

**Keywords:** structural health monitoring (SHM), vision-language models (VLMs), crack segmentation, causal reasoning, nondestructive evaluation (NDE), damage prognosis, physics-informed AI, fracture mechanics

---

## Abstract
Assessing the condition of civil and aerospace structures requires not only detecting surface defects, but also reasoning about their physical causes, verifying hypotheses against structural mechanics and nondestructive evaluation (NDE) evidence, and forecasting damage progression under future service conditions. Purely data-driven computer vision models struggle to generalize across diverse structural typologies, loading regimes, and environmental conditions when physical causality is ignored. Conversely, general-purpose Vision-Language Models (VLMs) can generate fluent diagnostic text, yet without explicit grounding they frequently hallucinate unmeasured loads, confuse pixel-coordinate orientation with structural member axes, or assign unwarranted causal certainty to ambiguous surface patterns.

This paper introduces a modular, four-stage framework—comprising `MixerCSeg`, `MedCausalX`, `StructuralVCR`, and `StructuralPrognosis`—that unifies pixel-level defect segmentation, structured vision-language reasoning, mechanics-informed verification, and longitudinal damage prognosis. First, `MixerCSeg` generates crack segmentation masks and extracts reproducible geometric descriptors, converting pixel measurements to physical units only when calibrated scale is verified. Second, `MedCausalX` adapts `Qwen2.5-VL` using structured Localization–Characterization–Mechanism–Verification (S-D-M-V) prompting, NDE sensor validation, strict JSON schema enforcement, and three ablation modes (`image_only`, `prompt_only`, `metrics_and_prompt`). Third, `StructuralVCR` pairs longitudinal inspections across matched imaging protocols, evaluates crack orientation relative to structural and reinforcement axes, computes Mode-I linear elastic fracture mechanics (LEFM) stress-intensity proxies ($K_I = Y \Delta\sigma \sqrt{\pi a}$), and cross-checks NDE readings (half-cell potential and ultrasonic pulse velocity) while strictly maintaining `causal_verdict = not_established` prior to expert review. Fourth, `StructuralPrognosis` orders longitudinal observations, computes within-series pseudotime, compares ordinary least squares (OLS) and physics-informed exponential growth baselines, and generates counterfactual loading and repair scenarios.

Across 145 verified CPU unit and integration tests (increased from 126 in the prior milestone) and synthetic longitudinal benchmarks, the framework achieves 100% schema enforcement, 100% accuracy on synthetic mechanics/NDE consistency checks, and substantial reductions in holdout forecasting error over a persistence baseline (0.00 percentage-point [pp] MAE for OLS on linear growth vs. 4.00 pp for persistence; 0.00 pp MAE for the physics-informed exponential model on accelerating growth vs. 3.31 pp for OLS and 7.84 pp for persistence). To demonstrate the full journal manuscript layout and planned evaluation protocol, Sections 3 and 4 also include clearly labeled **simulated placeholder** tables and figures for GPU-based `CrackMap` and Drexel field experiments pending execution on lab GPU hardware.

---

## 1. Introduction

### 1.1. Background and Motivation
Aging civil infrastructure—including reinforced concrete (RC) bridge decks, girders, retaining walls, pavements, and prestressed box beams—as well as aerospace structural components, faces continuous deterioration driven by cyclic mechanical loading, environmental chloride ingress, freeze–thaw cycles, material shrinkage, and fatigue crack propagation. Nondestructive evaluation (NDE) and routine visual inspection are primary mechanisms for identifying surface cracking, spalling, delamination, and corrosion-induced distress prior to structural failure. In conventional practice, however, human inspectors must manually synthesize heterogeneous evidence: visual crack maps, hammer-sounding or ultrasonic pulse velocity (UPV) measurements, half-cell potential surveys, structural drawings, and historical maintenance logs. This manual synthesis is labor-intensive, difficult to standardize across jurisdictions, and vulnerable to inter-inspector subjectivity.

Automated computer vision methods have made major strides in pixel-level crack segmentation using convolutional neural networks (CNNs), U-Net variants, Vision Transformers (ViTs), and state-space/mixer architectures such as `MixerCSeg`. Despite high pixel-level F1 and Intersection-over-Union (IoU) scores on benchmark datasets, segmentation masks alone are insufficient for engineering decision-making. A binary mask indicating that 3.4% of an image contains crack pixels does not answer the critical questions required by bridge owners or aerospace engineers: *Why did the crack form? Is the observed crack orientation consistent with diagonal shear, flexural tension, restrained shrinkage, or rebar corrosion? Are NDE readings consistent with active deterioration? And how rapidly will the defect evolve over the next inspection interval?*

### 1.2. Limitations of Purely Data-Driven AI and Ungrounded VLMs
Purely data-driven deep learning models trained on narrow visual benchmarks suffer from domain shift when deployed across structures with varying surface textures, lighting, camera stand-off distances, and background clutter. Equally important, standard supervised classifiers lack causal structure: they cannot distinguish spurious visual correlations (such as surface staining or formwork lines) from mechanics-driven distress.

Meanwhile, recent multimodal Foundation Models and Vision-Language Models (VLMs)—such as `Qwen2.5-VL`—offer an appealing mechanism for combining image understanding with domain text. Adapted medical reasoning frameworks such as `MedCausalX` have shown that explicit causal factorization (Localization → Characterization → Diagnosis → Verification) and reflective prompting improve diagnostic transparency. However, directly prompting an ungrounded VLM on structural photographs introduces four severe failure modes:
1. **Context Hallucination:** The model invents unmeasured parameters such as concrete compressive strength, rebar cover, loading magnitude, or crack width in millimeters when only uncalibrated RGB pixels are provided.
2. **Coordinate Confusion:** The model equates image-space pixel orientation (relative to the camera frame) with physical structural member axes (e.g., beam longitudinal axis or principal stress direction).
3. **Unverified Causal Overclaiming:** The model asserts a unique physical cause (e.g., "shear failure") from single-image geometry without load history, reinforcement details, or NDE confirmation.
4. **Absence of Longitudinal & Scenario Awareness:** Single-image VLMs cannot quantify progression rates across repeated inspections or project future damage under alternative loading or repair interventions.

### 1.3. Comparative Literature Landscape
Table 1 contrasts representative prior approaches in automated structural inspection against the proposed four-stage framework.

**Table 1.** Comparison of automated structural condition assessment paradigms.

| Paradigm | Defect Localization | Physical Scale & Geometry | VLM Causal Hypotheses | Mechanics / LEFM / NDE Checks | Longitudinal Prognosis & Scenarios | Abstention & Safety Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Classical CNN / U-Net Segmentation | Yes | Pixel-only | No | No | No | No |
| `MixerCSeg` (Upstream) | Yes | Pixel-only | No | No | No | No |
| Vibration / Stress-Wave DL (e.g., [1]) | Material/Defect ID | Time–frequency | No | Implicit dispersion | No | Majority voting |
| Generic Zero-Shot VLM | Coarse text | Hallucination risk | Unconstrained | No | No | Weak |
| **Proposed Four-Stage Framework** | **Yes (`MixerCSeg`)** | **Verified mm / null** | **S-D-M-V JSON (`MedCausalX`)** | **Yes (`StructuralVCR`)** | **OLS + Exp + Scenarios (`StructuralPrognosis`)** | **Strict (`not_established`)** |

### 1.4. Research Objectives and Contributions
Guided by the Project 7 research agenda—integrating generative AI with mechanics-based structural modeling and multimodal NDE data—this work makes four primary contributions:
1. **Decoupled Four-Stage Architecture:** We design and integrate `MixerCSeg`, `MedCausalX`, `StructuralVCR`, and `StructuralPrognosis` under a unified umbrella repository (`setup_repos.sh`), enabling independent GPU execution in the lab and reproducible CPU-only verification downstream.
2. **Evidence-Grounded Multimodal VLM Interface:** We enforce strict JSON input/output schemas, validate optional NDE measurements (`ultrasonic_pulse_velocity_mps`, `half_cell_potential_mv`, `delamination_detected`, `strain_microstrain`), preserve missing engineering context as explicit `null` values, and implement three prompt-level ablations (`image_only`, `prompt_only`, `metrics_and_prompt`).
3. **Physics- and NDE-Informed Verification (`StructuralVCR`):** We introduce a transparent verification layer that enforces temporal imaging comparability, normalizes free-text VLM hypotheses to canonical structural mechanisms, evaluates crack orientation relative to member/rebar axes, computes Mode-I LEFM stress-intensity proxies ($K_I$), and cross-checks NDE measurements while preventing premature causal claims.
4. **Longitudinal Prognosis and Counterfactual Scenario Generation (`StructuralPrognosis`):** We pair within-series pseudotime ordering with OLS linear and exponential physics-informed forecasting baselines, plus counterfactual scenario projections (`post_repair_arrest`, `baseline_loading`, `severe_exposure`, `increased_load`) evaluated on chronological holdouts.

![Four-Stage Architecture](results/chart_pipeline_architecture.png)

---

## 2. Methodology: Four-Stage Structural Condition Framework

### 2.1. Stage 1 — Crack Segmentation and Geometric Descriptors (`MixerCSeg`)
In Stage 1, `MixerCSeg` processes RGB inspection images to produce predicted crack probability maps $M \in \mathbb{R}^{H \times W}$. Following the upstream inference protocol while eliminating hardcoded GPU and path assumptions, `test.py` normalizes each non-zero prediction map by its per-image maximum and quantizes it to an 8-bit representation:

$$M_{\text{uint8}}(u, v) = \text{round}\!\left(\text{clip}\!\left(255 \cdot \frac{M(u, v)}{\max_{i,j} M(i, j)},\, 0,\, 255\right)\right)$$

For downstream analysis, `scores = M_uint8 / 255.0` is thresholded at $\tau \in (0, 1]$ (default $\tau = 0.5$) to obtain binary mask $B = \mathbb{I}[\text{scores} \ge \tau]$. From $B$, `research/damage_analysis.py` extracts:
- **Crack pixel count and coverage:** $N_c = \sum_{u,v} B(u, v)$ and $A_{\%} = 100 \cdot N_c / (H \cdot W)$.
- **Connected regions:** 8-connected component count $R_8$ computed via `cv2.connectedComponents`.
- **Bounding box:** Tight pixel bounding box $(x_{\min}, y_{\min}, w_{\text{px}}, h_{\text{px}})$.
- **Dominant axial orientation:** Let $\mathbf{p}_k = (x_k, y_k)^\top$ for $k = 1, \dots, N_c$ denote the foreground pixel coordinates, and let $\Sigma = \frac{1}{N_c} \sum_{k=1}^{N_c} (\mathbf{p}_k - \bar{\mathbf{p}})(\mathbf{p}_k - \bar{\mathbf{p}})^\top$ be the $2 \times 2$ covariance matrix with eigenvalues $\lambda_{\max} \ge \lambda_{\min} \ge 0$ and principal eigenvector $\mathbf{v}_{\max} = (v_x, v_y)^\top$. When $N_c \ge 2$, $\lambda_{\max} > 0$, and anisotropy satisfies $(\lambda_{\max} - \lambda_{\min}) / \lambda_{\max} > 0.1$, the dominant axial orientation (modulo $180^\circ$) is:

$$\theta_{\text{deg}} = \left(\text{atan2}(v_y, v_x) \cdot \frac{180}{\pi}\right) \bmod 180^\circ$$

Otherwise (e.g., isotropic patches or single pixels), $\theta_{\text{deg}}$ is explicitly recorded as `null`.

When a verified calibration factor $s$ (`physical_scale_mm_per_pixel` $> 0$) is provided, `compute_physical_metrics` computes crack area $A_{\text{mm}^2} = N_c \cdot s^2$, physical bounding box $(w_{\text{px}} s, h_{\text{px}} s)$, and maximum diagonal span $L_{\max} = \sqrt{(w_{\text{px}} s)^2 + (h_{\text{px}} s)^2}$. When $s$ is `null`, physical metrics remain uncomputed rather than guessed. Finally, `research/manifest_export.py` pairs image files and JSON reports by stem to generate validated manifests for Stage 2.

### 2.2. Stage 2 — Vision-Language Causal Reasoning (`MedCausalX`)
`MedCausalX` adapts `Qwen2.5-VL` (`Qwen2_5_VLForConditionalGeneration` in `transformers >= 4.49.0`) via explicit checkpoint staging (`research/checkpoint_loader.py`) supporting either base models (`--mode base`) or verified local PEFT LoRA adapters (`--mode adapter`, validating `adapter_config.json`, non-empty `adapter_model.safetensors`, `tokenizer_config.json`, and vocabulary compatibility).

Before any model invocation, `research/structural_evidence.py` validates every JSON damage report—checking mask dimensions, pixel count consistency, bounding-box containment, finite orientation in $[0, 180)$, and optional `nde_measurements` (validating finite numbers, booleans, and strings). Missing engineering context (`physical_scale_mm_per_pixel`, `loading_conditions`, `material_properties`, `inspection_history`) is explicitly enumerated in `missing_context` and passed to the VLM prompt with strict instructions never to invent absent data.

To quantify the impact of quantitative segmentation descriptors and causal prompting, `research/structural_prompts.py` implements three experimental ablations:
- **Ablation A (`image_only`):** Supplies only the inspection image, query, and strict JSON output schema.
- **Ablation B (`prompt_only`):** Supplies the image, structural S-D-M-V guidance, and engineering/NDE context while withholding `MixerCSeg` pixel descriptors.
- **Ablation C (`metrics_and_prompt`):** Full evidence-grounded prompt combining image, S-D-M-V instructions, `MixerCSeg` descriptors, and NDE context.

Inference uses greedy decoding (`do_sample=False`, `num_beams=1`) and decodes only newly generated tokens. `research/structural_response.py` enforces strict JSON parsing—rejecting duplicate keys, `NaN`/`Infinity`, Markdown fences, or missing keys (`localization`, `characterization`, `hypotheses`, `verification`, `conclusion`) without silently repairing malformed model outputs.

### 2.3. Stage 3 — Mechanics- and NDE-Informed Verification (`StructuralVCR`)
`StructuralVCR` pairs repeated inspections $(I_{t-1}, I_t)$ matching `(asset_id, region_id)` with strictly increasing timezone-aware timestamps ($\Delta t > 0$). It verifies comparability across `mask_width_px`, `mask_height_px`, `threshold`, `view_id`, `protocol_id`, and `model_id` before computing pixel coverage deltas ($\Delta A_{\%}$) and axial orientation shifts. `counterfactuals.py` classifies observed changes into mutually exclusive scenario bands (`stable`: $|\Delta A_{\%}| \le \delta$; `increasing`: $\Delta A_{\%} > \delta$; `decreasing`: $\Delta A_{\%} < -\delta$) given researcher-specified repeatability tolerance $\delta$.

Second, `mechanics_models.py` normalizes free-text VLM hypotheses to canonical structural mechanisms (`shear`, `flexure`, `shrinkage`, `corrosion`, `fatigue`, `delamination`) and runs three physics-informed checks:
1. **Crack Orientation vs. Structural Member / Rebar Axis:** Given `member_axis_deg` or `rebar_axis_deg` ($\theta_{\text{ref}}$), the axial angle difference is:
   $$\Delta\theta = \min\Big(|\theta_{\text{deg}} - \theta_{\text{ref}}| \bmod 180^\circ,\; 180^\circ - (|\theta_{\text{deg}} - \theta_{\text{ref}}| \bmod 180^\circ)\Big)$$
   Consistency windows are: `flexure` ($65^\circ \le \Delta\theta \le 90^\circ$), `shear` ($25^\circ \le \Delta\theta \le 65^\circ$), `corrosion` ($\Delta\theta \le 25^\circ$ along reinforcement), and `shrinkage` (isotropic / unoriented `dominant_orientation_deg is None`).
2. **Mode-I LEFM Stress-Intensity Proxy:** For load-driven cracking (`fatigue`, `flexure`, `shear`), when cyclic stress range $\Delta\sigma$ (MPa), geometry factor $Y$ (default $1.12$), calibrated crack length $a = L_{\max} / 1000$ (m), and threshold $\Delta K_{\text{th}}$ ($\text{MPa}\sqrt{\text{m}}$) are supplied:
   $$K_I = Y\,\Delta\sigma\,\sqrt{\pi a}$$
   Values $K_I \ge \Delta K_{\text{th}}$ are flagged `consistent` with propagation, whereas $K_I < \Delta K_{\text{th}}$ are flagged `conflicting`.
3. **NDE Cross-Checks:** For `corrosion`, half-cell potential $E_{\text{hc}} \le -350\text{ mV}$ vs. CSE is `consistent` with high corrosion activity, whereas $E_{\text{hc}} \ge -200\text{ mV}$ is `conflicting` (intermediate values remain `insufficient_data`). For `delamination`, `delamination_detected = True` or ultrasonic pulse velocity $\text{UPV} < 3000\text{ m/s}$ supports internal voiding/delamination.

Third, `engineering_rules.py` inventories required domain documentation (Table 8) and `verification.py` synthesizes temporal scenarios, evidence inventories, and mechanics assessments while locking `causal_verdict = "not_established"` until expert sign-off.

![LEFM Stress-Intensity Curves](results/chart_lefm_curves.png)

### 2.4. Stage 4 — Longitudinal Trajectory and Scenario Prognosis (`StructuralPrognosis`)
For comparable chronological inspection sequences $\{ (t_i, y_i) \}_{i=1}^n$ where $t_i$ is elapsed days since $t_1 = 0$ and $y_i \in [0, 100]$ is predicted crack coverage (%), `StructuralPrognosis` computes:
1. **Within-Series Pseudotime:** $p_i = (y_i - \min_j y_j) / (\max_j y_j - \min_j y_j)$ when $\max_j y_j > \min_j y_j$, else `null` (constant trajectory).
2. **OLS Linear Baseline:** Fits $\hat{y}(t) = \beta_0 + \beta_1 t$ for $n \ge 3$ and forecast horizon $h \le t_n - t_1$, reporting residual RMSE $s_e$ and a heuristic $2\sigma$ prediction interval clipped to $[0, 100]\%$.
3. **Physics-Informed Exponential Baseline (`physics_prognosis.py`):** Motivated by accelerating damage and Paris-law crack growth under sustained cyclic loading, fits $\ln y_i = a + b t_i$ for strictly positive observations ($y_i > 0$), projecting $\hat{y}(t_n + h) = \min(100, \exp(a + b(t_n + h)))$ and abstaining if $y_i \le 0$ or $n < 3$.
4. **Counterfactual Scenario Generation (`generate_scenarios`):** Projects Day $t_n + h$ bounded coverage under four explicit rate multipliers $m_k$: `post_repair_arrest` ($m=0.0$), `baseline_loading` ($m=1.0$), `severe_exposure` ($m=1.25$), and `increased_load` ($m=1.5$), i.e., $\hat{y}_k = \text{clip}(y_n + \beta_1 m_k h,\, 0,\, 100)$.

---

## 3. Experimental Setup, Hyperparameters, and Datasets

### 3.1. Repository Architecture and CPU Verification *(Verified)*
All four component repositories are synchronized via a thin umbrella repository (`setup_repos.sh`) on `structural-research` branches, with an end-to-end CPU integration runner (`run_e2e_cpu_check.py`). Table 2 and Figure 3 summarize the growth in verified CPU unit and integration tests between the 11/30 standup and the 12/06 milestone.

**Table 2.** Verified CPU unit and integration test coverage across repositories (all passing).

| Repository | 11/30 Meeting | 12/06 Current | Key Verified Capabilities Added |
| :--- | :---: | :---: | :--- |
| `MixerCSeg` | 8 | 11 | Calibrated mm/mm² metrics, `MedCausalX` manifest export |
| `MedCausalX` | 44 | 46 | NDE measurement validation, 3 ablation modes, `Qwen2_5_VL` loader fix |
| `StructuralVCR` | 45 | 53 | Mechanics/LEFM/NDE consistency, `fatigue` & `delamination` rules |
| `StructuralPrognosis` | 29 | 35 | Exponential physics baseline, counterfactual scenarios, multi-model MAE |
| **Total** | **126** | **145** | **End-to-end CPU pipeline check (`PASS`)** |

![CPU Test Coverage](results/chart_test_coverage.png)

### 3.2. Model Configurations and Hyperparameters *(Planned GPU & Verified CPU)*
Table 3 summarizes the model architectures, training/inference hyperparameters, and hardware requirements across the GPU and CPU stages.

**Table 3.** Architectural and hyperparameter summary across pipeline stages.

| Component | Base / Formulation | Key Hyperparameters / Parameters | Execution Target |
| :--- | :--- | :--- | :--- |
| `MixerCSeg` | Mixer-based crack segmentor | Input $512 \times 512$, threshold $\tau = 0.5$, per-image uint8 scaling | Lab GPU (`cuda:0`) |
| `MedCausalX` (Base) | `Qwen/Qwen2.5-VL-32B-Instruct` (or `7B`) | `bfloat16`, `do_sample=False`, `num_beams=1`, `max_new_tokens=2048` | Lab GPU (A100 / 2×4090) |
| `MedCausalX` (LoRA SFT) | PEFT LoRA (`q_proj`, `k_proj`, `v_proj`) | Rank $r=64$, $\alpha=128$, dropout $0.05$, AdamW ($\text{lr}=1\times 10^{-6}$) | Lab GPU (ZeRO-3 / SFT) |
| `StructuralVCR` | Rule + LEFM + NDE verification | Axial bands ($\pm 25^\circ / 65^\circ\text{–}90^\circ$), $Y=1.12$, $\Delta K_{\text{th}}$, ASTM C876 | CPU (Stdlib) |
| `StructuralPrognosis` | OLS + Log-Linear Exponential | Min $n=3$, horizon $h \le t_n - t_1$, multipliers $\{0.0, 1.0, 1.25, 1.5\}$ | CPU (Stdlib) |

### 3.3. Datasets and Asset-Level Partitioning *(Simulated Placeholder — Pending Lab Execution)*
> **Note:** Table 4 presents **simulated placeholder** dataset counts illustrating the asset-level splitting protocol (strictly separating assets across train/validation/test to prevent data leakage) for the upcoming lab GPU experiments.

**Table 4.** *(Simulated Placeholder)* Planned dataset partitions for GPU evaluation and fine-tuning.

| Dataset | Structural Domain | Train Assets | Val Assets | Test Assets | Modalities Included |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `CrackMap` (Upstream) | Pavement / Concrete Surfaces | 80 *(sim.)* | 10 *(sim.)* | 30 *(sim.)* | RGB images + binary crack masks |
| Drexel Bridge & Beam Set | RC Girders & Decks | 18 *(sim.)* | 4 *(sim.)* | 8 *(sim.)* | RGB + mm scale + UPV / half-cell NDE |
| Longitudinal Monitoring Subset | Multi-epoch RC Members | — | — | 12 *(sim.)* | 3–6 chronological inspections per asset |

---

## 4. Results and Discussion

### 4.1. Crack Segmentation and Threshold Sensitivity *(Simulated Placeholder — Pending Lab GPU Runs)*
Table 5 and Figure 4 illustrate the planned `MixerCSeg` evaluation across `CrackMap` (upstream baseline), zero-shot evaluation on the Drexel structural dataset, and domain-adapted fine-tuning. Because upstream `test.py` normalizes any non-zero mask to a maximum of 255, evaluating threshold sensitivity ($\tau \in [0.2, 0.8]$) on both cracked and crack-free surfaces is essential to avoid false positives from weak noise activations.

**Table 5.** *(Simulated Placeholder)* Expected `MixerCSeg` segmentation performance across datasets.

| Dataset / Evaluation Regime | Threshold $\tau$ | IoU | Dice / F1 | Precision | Recall | Crack-Free FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CrackMap` Test (Pretrained) | 0.50 | 0.74 *(sim.)* | 0.85 *(sim.)* | 0.86 *(sim.)* | 0.84 *(sim.)* | 0.09 *(sim.)* |
| Drexel Set (Zero-Shot) | 0.50 | 0.61 *(sim.)* | 0.75 *(sim.)* | 0.72 *(sim.)* | 0.79 *(sim.)* | 0.18 *(sim.)* |
| Drexel Set (Zero-Shot, Tuned $\tau$) | 0.60 | 0.64 *(sim.)* | 0.78 *(sim.)* | 0.79 *(sim.)* | 0.77 *(sim.)* | 0.11 *(sim.)* |
| Drexel Set (Fine-Tuned) | 0.50 | **0.71** *(sim.)* | **0.83** *(sim.)* | **0.84** *(sim.)* | **0.82** *(sim.)* | **0.06** *(sim.)* |

![Threshold Sensitivity](results/chart_sensitivity_threshold.png)

### 4.2. VLM Causal Reasoning Ablations and Training Dynamics *(Simulated Placeholder — Pending Lab GPU Runs)*
Table 6 and Figure 5 compare the three prompt-level ablations (`image_only`, `prompt_only`, `metrics_and_prompt`) alongside a fine-tuned LoRA adapter (`+ LoRA SFT`). Adding explicit `MixerCSeg` geometric descriptors and S-D-M-V grounding (`metrics_and_prompt`) is designed to raise JSON schema compliance while reducing unsupported physical claims. Figures 6 and 7 show simulated LoRA training/validation loss convergence and mechanism classification confusion across the four primary concrete mechanisms (`shear`, `flexure`, `shrinkage`, `corrosion`).

**Table 6.** *(Simulated Placeholder)* Expected `MedCausalX` ablation comparison on held-out structural cases.

| Ablation Mode | Schema-Valid Rate | End-to-End Valid Rate | Evidence Grounding (1–5) | Unsupported Claims Rate | Abstention Appropriateness |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `image_only` (Baseline A) | 0.88 *(sim.)* | 0.86 *(sim.)* | 2.4 *(sim.)* | 0.34 *(sim.)* | 0.41 *(sim.)* |
| `prompt_only` (Baseline B) | 0.94 *(sim.)* | 0.93 *(sim.)* | 3.6 *(sim.)* | 0.16 *(sim.)* | 0.72 *(sim.)* |
| `metrics_and_prompt` (Ours, C) | 0.97 *(sim.)* | 0.96 *(sim.)* | 4.3 *(sim.)* | 0.07 *(sim.)* | 0.89 *(sim.)* |
| `metrics_and_prompt` + LoRA (D) | **0.99** *(sim.)* | **0.98** *(sim.)* | **4.6** *(sim.)* | **0.03** *(sim.)* | **0.94** *(sim.)* |

![VLM Ablation Comparison](results/chart_vlm_ablations.png)

![Training Curves](results/chart_training_curves.png)

![Mechanism Confusion Matrix](results/chart_confusion_matrix.png)

### 4.3. Mechanics and NDE Consistency Verification *(Verified CPU Benchmark)*
To validate `StructuralVCR` independently of VLM training, we evaluated four controlled synthetic inspection cases and verified the complete evidence rule matrix (Tables 7 and 8). Across all four cases, `StructuralVCR` achieved 100% expected consistency/conflict detection while maintaining `causal_verdict = "not_established"`.

**Table 7.** Verified `StructuralVCR` synthetic mechanics and NDE consistency cases.

| Test Case | Hypothesized Mechanism | Crack Angle vs. Axis | LEFM / NDE Input | Orientation Check | LEFM / NDE Check | Overall Consistency |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| Case V1 | `Diagonal shear cracking` → `shear` | 45.0° vs. 0° axis | $\Delta\sigma=80\text{ MPa}, \Delta K_{\text{th}}=5.0$ | `consistent` | `consistent` ($K_I > 5.0$) | **`consistent`** |
| Case V2 | `flexure` | 45.0° vs. 45° axis | None supplied | `conflicting` | `insufficient_data` | **`conflicting`** |
| Case V3 | `corrosion` | 0.0° vs. 0° rebar | $E_{\text{hc}} = -410\text{ mV}$ | `consistent` | `consistent` ($\le -350\text{ mV}$) | **`consistent`** |
| Case V4 | `possible shear damage` (unmapped) | — | None supplied | `insufficient_data` | `insufficient_data` | **`unknown_mechanism`** |

**Table 8.** Engineering evidence requirements inventoried by `StructuralVCR/research/engineering_rules.py`.

| Canonical Mechanism | Required Researcher-Reviewed Evidence Keys |
| :--- | :--- |
| `shear` | `member_geometry`, `load_history`, `reinforcement_details`, `crack_mapping` |
| `flexure` | `member_geometry`, `load_history`, `reinforcement_details`, `crack_mapping` |
| `shrinkage` | `material_history`, `curing_conditions`, `restraint_conditions`, `crack_mapping` |
| `corrosion` | `exposure_history`, `reinforcement_details`, `corrosion_inspection`, `crack_mapping` |
| `fatigue` | `load_history`, `stress_cycles`, `material_toughness`, `crack_mapping` |
| `delamination` | `nde_inspection`, `exposure_history`, `member_geometry`, `crack_mapping` |

### 4.4. Prognosis Holdout Error vs. Baseline *(Verified CPU Synthetic Benchmark)*
Table 9 and Figure 8 compare holdout Mean Absolute Error (MAE, in percentage points) across three synthetic 3-observation + 1-holdout longitudinal regimes: **Linear** (20%, 24%, 28% → 32%), **Accelerating** (10%, 14%, 19.6% → 27.44%), and **Arrested** (15%, 15%, 15% → 15%).

**Table 9.** Verified holdout MAE (percentage points) on synthetic longitudinal regimes.

| Trajectory Regime | Observed Series (Days 0, 5, 10) | Holdout (Day 15) | Persistence MAE (pp) | OLS Linear MAE (pp) | Physics-Informed (Exp) MAE (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear | 20.0%, 24.0%, 28.0% | 32.0% | 4.00 | **0.00** | 1.29 |
| Accelerating | 10.0%, 14.0%, 19.6% | 27.44% | 7.84 | 3.31 | **0.00** |
| Arrested | 15.0%, 15.0%, 15.0% | 15.0% | 0.00 | 0.00 | 0.00 |

![Prognosis Holdout MAE](results/chart_prognosis_mae.png)

As expected theoretically, OLS linear regression achieves zero error on strictly linear progression but systematically underpredicts accelerating crack growth (3.31 pp error). Conversely, the log-linear exponential baseline captures accelerating growth with 0.00 pp error while agreeing with both persistence and OLS (0.00 pp) when damage is arrested.

### 4.5. Counterfactual Damage Scenario Generation *(Verified CPU Synthetic Benchmark)*
Table 10 and Figure 9 summarize the Day 15 counterfactual scenario projections for the accelerating trajectory (Day 10 coverage = 19.6%), demonstrating how `StructuralPrognosis` surfaces distinct deterioration bounds under repair, baseline, environmental exposure, and increased live-load assumptions.

**Table 10.** Verified Day 15 counterfactual scenario projections for the accelerating case.

| Scenario Name | Rate Multiplier | Projected Coverage (Day 15) | Delta from Day 10 | Physical / Operational Assumption |
| :--- | :---: | :---: | :---: | :--- |
| `post_repair_arrest` | 0.00× | **19.60%** | +0.00 pp | Effective repair arrests further crack growth |
| `baseline_loading` | 1.00× | **24.40%** | +4.80 pp | Continuation of observed loading and exposure |
| `severe_exposure` | 1.25× | **25.60%** | +6.00 pp | Accelerated corrosion/environmental exposure |
| `increased_load` | 1.50× | **26.80%** | +7.20 pp | Elevated cyclic or live-load demand |

![Counterfactual Scenario Trajectories](results/chart_scenario_trajectories.png)

### 4.6. Illustrative Structural Case Studies *(Simulated Placeholder — Pending Field Validation)*
To illustrate end-to-end interpretability across realistic civil structures, Table 11 outlines four representative diagnostic profiles combining `MixerCSeg`, `MedCausalX`, `StructuralVCR`, and `StructuralPrognosis`.

**Table 11.** *(Simulated Placeholder)* Representative structural condition assessment case studies.

| Asset Case | Visual & Geometric Evidence | NDE & Context | VLM Hypothesis | `StructuralVCR` Audit | `StructuralPrognosis` Actionability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CS-1: RC Bridge Girder Web** *(sim.)* | 45° diagonal crack near support; 2.1% area | $E_{\text{hc}}=-180\text{ mV}$; high shear zone | `shear` | Orientation & LEFM `consistent`; awaiting load history | Priority shear-capacity check; increased-load scenario |
| **CS-2: Bridge Deck Soffit** *(sim.)* | Longitudinal crack parallel to rebar; 3.8% area | $E_{\text{hc}}=-420\text{ mV}$; $\text{UPV}=2750\text{ m/s}$ | `corrosion` + `delamination` | Rebar alignment & NDE `consistent` | Schedule chloride/cover remediation; track `severe_exposure` |
| **CS-3: Early-Age Slab** *(sim.)* | Multi-branch map cracking; `orientation = null` | Early age, restrained edges, no load | `shrinkage` | Isotropic pattern `consistent` | Monitor stability; expect `post_repair_arrest` |
| **CS-4: Uncalibrated Photo** *(sim.)* | 1.4% mask coverage; missing `view_id` & scale | All context `null` | `unknown` | Incomparable & `insufficient_evidence` | Abstains from forecast; requests calibrated re-inspection |

---

## 5. Limitations and Future Work
Several methodological and empirical limitations remain before field deployment:
1. **Pending GPU & Real-Data Validation:** All segmentation IoU, VLM ablation, and case-study tables marked `*(sim.)*` are placeholders; real accuracy and calibration must be measured on `CrackMap` and Drexel structural datasets using the lab GPU servers.
2. **Per-Image Score Normalization:** `MixerCSeg`'s upstream uint8 max-scaling scales the peak pixel in any non-zero prediction to 255, meaning weak noise on crack-free images can trigger `crack_detected = true` unless threshold calibration or logit-level thresholding is validated.
3. **2D Pixel Geometry vs. 3D Structural Mechanics:** `StructuralVCR`'s LEFM and orientation checks rely on 2D surface crack traces and user-asserted `member_axis_deg` / `physical_scale_mm_per_pixel`; they are screening heuristics rather than full 3D finite-element fracture simulations.
4. **Longitudinal Sample Size & Heuristic Intervals:** Both OLS and exponential baselines require at least three comparable, registered inspections ($n \ge 3$) and report uncalibrated residual bands.

Immediate next steps are: (1) executing `MixerCSeg` and `MedCausalX` ablations on lab GPUs, (2) evaluating zero-shot vs. LoRA-adapted VLM accuracy with structural engineering experts, and (3) validating `StructuralVCR` and `StructuralPrognosis` on multi-epoch field inspection datasets.

---

## Acknowledgments
We thank the Drexel University structural health monitoring research group and lab assistants for supporting GPU execution, dataset preparation, and experimental evaluation.

## Data and Code Availability
All source code, unit tests, CPU benchmarks, and generated figures are available in the Project 7 umbrella repository (`https://github.com/haripatel788/structural-condition-project7`) and its four component repositories (`MixerCSeg`, `MedCausalX`, `StructuralVCR`, and `StructuralPrognosis`) on the `structural-research` branch.

---

## References
[1] Iqbal K I M, Sjoblom K, Haas C N, Bartoli I and Ebrahimkhanlou A 2026 Noninvasive identification of lead water service lines using hammer-induced stress waves *Smart Mater. Struct.* **35** 075007  
[2] `MixerCSeg` upstream repository: https://github.com/spiderforest/MixerCSeg  
[3] `MedCausalX` upstream repository: https://github.com/zhcz328/MedCausalX  
[4] Qwen Team 2025 Qwen2.5-VL Technical Report (arXiv:2502.13923)  
[5] Hu E J, Shen Y, Wallis P, Allen-Zhu Z, Li Y, Wang S, Wang L and Chen W 2022 LoRA: Low-rank adaptation of large language models *Int. Conf. Learn. Represent. (ICLR)*  
[6] Pearl J 2009 *Causality: Models, Reasoning, and Inference* 2nd edn (Cambridge: Cambridge University Press)  
[7] ASTM C876-22b 2022 *Standard Test Method for Corrosion Potentials of Uncoated Reinforcing Steel in Concrete* (West Conshohocken, PA: ASTM International)  
[8] ASTM C597-22 2022 *Standard Test Method for Ultrasonic Pulse Velocity Through Concrete* (West Conshohocken, PA: ASTM International)  
[9] Paris P and Erdogan F 1963 A critical analysis of crack propagation laws *J. Basic Eng.* **85** 528–33  
[10] Anderson T L 2017 *Fracture Mechanics: Fundamentals and Applications* 4th edn (Boca Raton, FL: CRC Press)  
[11] Farrar C R and Worden K 2012 *Structural Health Monitoring: A Machine Learning Perspective* (Chichester: Wiley)  
[12] Spencer B F, Hoskere V and Narazaki Y 2019 Advances in computer vision-based civil infrastructure inspection and monitoring *Engineering* **5** 199–222  
[13] Dorafshan S, Thomas R J and Maguire M 2018 Comparison of deep convolutional neural networks and edge detectors for image-based crack detection in concrete *Constr. Build. Mater.* **186** 1031–45  
[14] Cha Y J, Choi W and Büyüköztürk O 2017 Deep learning-based crack damage detection using convolutional neural networks *Comput.-Aided Civ. Infrastruct. Eng.* **32** 361–78  
[15] Yang X, Li H, Yu Y, Luo X, Huang T and Yang X 2018 Automatic pixel-level crack detection and measurement using fully convolutional network *Comput.-Aided Civ. Infrastruct. Eng.* **33** 1090–109  
[16] Ebrahimkhanlou A and Salamone S 2018 Single-sensor acoustic emission source localization in plate-like structures using deep learning *Aerospace* **5** 50  
[17] Bao Y, Tang Z, Li H and Zhang Y 2019 Computer vision and deep learning-based data anomaly detection method for structural health monitoring *Struct. Health Monit.* **18** 401–21  
[18] Avci O, Abdeljaber O, Kiranyaz S, Hussein M, Gabbouj M and Inman D J 2021 A review of vibration-based damage detection in civil structures: from traditional methods to machine learning and deep learning applications *Mech. Syst. Signal Process.* **147** 107077  
[19] Koch C, Georgieva K, Kasireddy V, Akinci B and Fieguth P 2015 A review on computer vision based defect detection and condition assessment of concrete and asphalt civil infrastructure *Adv. Eng. Inform.* **29** 196–210  
[20] Moon K R, van Dijk D, Wang Z, Gigante S, Burkhardt D B, Chen W S, Yim K, van den Elzen A, Hirn M J, Coifman R R, Ivanova N B, Wolf G and Krishnaswamy S 2019 Visualizing structure and transitions in high-dimensional biological data *Nat. Biotechnol.* **37** 1482–92  
