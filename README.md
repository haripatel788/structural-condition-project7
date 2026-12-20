# Project 7: Explainable Structural Condition Assessment for Stage-2 RC Shear Walls

End-to-end research pipeline integrating crack segmentation & topology extraction, vision-language causal reasoning, FEMA 306 / ASCE 41-23 mechanics verification, and longitudinal baselines across four repositories (all on `structural-research` branches):

1. **`MixerCSeg/`** — Crack segmentation inference (`test.py`), pixel/physical-scale descriptors (`research/damage_analysis.py`), plus skeleton crack width, Shi-Tomasi/BFS crack-to-graph features, edge-wise crack-type ratios (flexural vs. diagonal shear), and multifractal transition cues (`research/crack_topology.py`), and manifest export (`research/manifest_export.py`).
2. **`MedCausalX/`** — Evidence validation for crack types, width, graph/multifractal features, RC wall design parameters, and $\lambda_k$ proxies (`research/structural_evidence.py`), mechanism-aware S-D-M-V & ablation prompts (`research/structural_prompts.py`), explicit Qwen2.5-VL base/LoRA loading (`research/checkpoint_loader.py`), and strict JSON validation (`research/structural_response.py`).
3. **`StructuralVCR/`** — Longitudinal comparability (`research/temporal_comparison.py`), counterfactual coverage scenarios (`research/counterfactuals.py`), FEMA 306 RC1A/RC1B crack-width pre-screening, edge-wise orientation & $\lambda_k$ plausibility checks, NDE consistency, and fatigue-scoped LEFM (`research/mechanics_models.py`), plus evidence inventories (`research/engineering_rules.py`).
4. **`StructuralPrognosis/`** — Interim chronological trajectory, pseudotime, OLS & exponential coverage baselines (`research/physics_prognosis.py`), pending calibration against cyclic $\lambda_k$-vs-drift experimental data.

## Setup (Clone or Update All 4 Repos)
```bash
bash setup_repos.sh
```

## CPU Verification (Local)
```bash
MixerCSeg/.venv/bin/python -B -m unittest discover -s MixerCSeg/tests -v
(cd MedCausalX && python3 -B -m unittest discover -s tests -v)
(cd StructuralVCR && python3 -B -m unittest discover -s tests -v)
(cd StructuralPrognosis && python3 -B -m unittest discover -s tests -v)
MixerCSeg/.venv/bin/python -B run_e2e_cpu_check.py
```

## Lab GPU Execution (For Lab Assistants)
1. **Segmentation (`MixerCSeg`)**:
   ```bash
   cd MixerCSeg
   PYTHON=python bash run_research.sh /data/CrackMap /models/checkpoint.pth ./results/smoke_test cuda:0 5
   ```
2. **VLM Causal Reasoning (`MedCausalX`)**:
   ```bash
   cd MedCausalX
   bash run_structural.sh --mode base --manifest /data/manifest.json --output results/smoke_test --limit 5 --ablation metrics_and_prompt
   ```
3. **Verification & Prognosis (`StructuralVCR`, `StructuralPrognosis`)**:
   Run CPU-only on exported reports via `StructuralVCR/run_verification.sh` and `StructuralPrognosis/run_prognosis.sh`.
