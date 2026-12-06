# Project 7: Generative AI for Causal Reasoning, Diagnosis, and Prognosis of Structural Condition

End-to-end research pipeline integrating crack segmentation, vision-language causal reasoning, mechanics/NDE verification, and physics-informed prognosis across four repositories (all on `structural-research` branches):

1. **`MixerCSeg/`** — Crack segmentation inference (`test.py`), pixel/physical-scale damage descriptors (`research/damage_analysis.py`), and downstream manifest export (`research/manifest_export.py`).
2. **`MedCausalX/`** — Multimodal evidence validation including NDE measurements (`research/structural_evidence.py`), S-D-M-V & ablation prompts (`research/structural_prompts.py`), explicit Qwen2.5-VL base/LoRA loading (`research/checkpoint_loader.py`), and strict JSON validation (`research/structural_response.py`).
3. **`StructuralVCR/`** — Longitudinal comparability (`research/temporal_comparison.py`), counterfactual coverage scenarios (`research/counterfactuals.py`), mechanics/LEFM/NDE consistency checks (`research/mechanics_models.py`), and evidence inventories (`research/engineering_rules.py`).
4. **`StructuralPrognosis/`** — Chronological trajectory ordering, within-series pseudotime, OLS & physics-inspired exponential growth baselines, counterfactual loading/repair scenarios (`research/physics_prognosis.py`), and holdout evaluation (`research/evaluation.py`).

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
