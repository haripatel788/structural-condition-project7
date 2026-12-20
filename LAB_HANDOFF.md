# Lab Handoff Guide — Project 7 Structural Condition Pipeline

Simple step-by-step instructions for running the pipeline on the lab GPU machines.

---

## Important: Datasets & Checkpoints Are Not in GitHub
Only small synthetic JSON examples (`examples/`) are included in the repositories. Before running on GPU, you will need:
- **`MixerCSeg`**: Download the upstream dataset (e.g., `CrackMap`) and matching pretrained checkpoint from the Google Drive links in `MixerCSeg/RESEARCH.md`.
- **`MedCausalX`**: `Qwen/Qwen2.5-VL-32B-Instruct` (or `Qwen/Qwen2.5-VL-7B-Instruct` if VRAM is limited) downloads automatically from Hugging Face on first run.
- **Your own structural data**: Your lab's structural inspection images (and any available scale, NDE, loading, or longitudinal metadata).

---

## Step 1: Clone Everything
```bash
git clone https://github.com/haripatel788/structural-condition-project7.git
cd structural-condition-project7
bash setup_repos.sh
```

Verify the CPU pipeline works out of the box:
```bash
python3 -B run_e2e_cpu_check.py
```

---

## Step 2: Run `MixerCSeg` (GPU — Crack Segmentation & Topology)
Activate your lab CUDA Python environment, then run a **5-image smoke test** first (optionally pass `SCALE_MM_PX` and `MEMBER_AXIS_DEG` to calibrate physical crack widths and wall vs. beam axes):
```bash
cd MixerCSeg
SCALE_MM_PX=0.5 MEMBER_AXIS_DEG=90.0 PYTHON=python bash run_research.sh /path/to/CrackMap /path/to/checkpoint.pth ./results/smoke_test cuda:0 5
```
- Inspect `./results/smoke_test/*_pre.png`, `*_lab.png`, and `damage_reports/*.json` (which now include `crack_profile`, `width_metrics`, `graph_features`, and `multifractal_features`).
- If the smoke test succeeds, run the full split into a **new** output directory by omitting `5`.

---

## Step 3: Export Manifest & Run `MedCausalX` (GPU — VLM Causal Reasoning)
Build a manifest pairing your images with `MixerCSeg`'s `damage_reports/`:
```bash
python3 -c "
import sys; sys.path.insert(0, 'MixerCSeg')
from research.manifest_export import build_medcausalx_manifest
build_medcausalx_manifest('/path/to/images', 'MixerCSeg/results/smoke_test/damage_reports', 'MedCausalX/manifest.json')
"
```

Validate the manifest without loading the GPU model:
```bash
cd MedCausalX
bash run_structural.sh --mode base --manifest manifest.json --output results/dry_check --limit 5 --dry-run
```

Run the **5-case GPU smoke test** (add `--model-name Qwen/Qwen2.5-VL-7B-Instruct` if 32B does not fit in VRAM):
```bash
bash run_structural.sh --mode base --manifest manifest.json --output results/smoke_test --limit 5 --ablation metrics_and_prompt
```

For paper ablations on the same held-out cases, also run `--ablation image_only` and `--ablation prompt_only` into separate output directories.

---

## Step 4: Build Downstream Manifests & Run `StructuralVCR` / `StructuralPrognosis` (CPU)
Merge `MixerCSeg` `damage_reports/`, `MedCausalX` `results.jsonl`, and an asset/timestamp metadata JSON (`[{"image_id", "asset_id", "region_id", "observed_at", ...}]`) using `build_downstream_manifests.py`:
```bash
python3 build_downstream_manifests.py \
  --reports-dir MixerCSeg/results/smoke_test/damage_reports \
  --results-jsonl MedCausalX/results/smoke_test/results.jsonl \
  --metadata /path/to/inspection_metadata.json \
  --vcr-out StructuralVCR/vcr_manifest.json \
  --prognosis-out StructuralPrognosis/prognosis_manifest.json
```

Then run verification and prognosis:
- **Verification (`StructuralVCR`)**:
  ```bash
  cd StructuralVCR
  bash run_verification.sh --manifest /path/to/vcr_manifest.json --output results/vcr_run
  ```
- **Prognosis (`StructuralPrognosis`)**:
  ```bash
  cd StructuralPrognosis
  bash run_prognosis.sh --manifest /path/to/prognosis_manifest.json --output results/prognosis_run
  ```

---

## Step 5: Moving to Your Own Data & Fine-Tuning (If Needed)
1. Split your dataset **by structure/asset** (never randomly by image) before any tuning.
2. Run **Steps 2–4 zero-shot** on your data first to measure baseline performance.
3. Fine-tune only where needed:
   - **`MixerCSeg`**: Fine-tune on your labeled crack masks if zero-shot segmentation IoU/F1 is low.
   - **`MedCausalX`**: Fine-tune a Qwen2.5-VL LoRA adapter on your training split, then evaluate with `--mode adapter --checkpoint /path/to/adapter` on your held-out assets.
