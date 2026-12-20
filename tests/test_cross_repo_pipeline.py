"""Cross-repo CPU integration tests covering MixerCSeg -> MedCausalX -> StructuralVCR -> StructuralPrognosis."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from build_downstream_manifests import build_downstream_manifests

ROOT = Path(__file__).resolve().parents[1]


def _load_module(repo_name, module_path, attr):
    for name in list(sys.modules):
        if name == 'research' or name.startswith('research.'):
            del sys.modules[name]
    repo_dir = str(ROOT / repo_name)
    sys.path.insert(0, repo_dir)
    try:
        mod = __import__(module_path, fromlist=[attr])
        return getattr(mod, attr)
    finally:
        sys.path.pop(0)
        for name in list(sys.modules):
            if name == 'research' or name.startswith('research.'):
                del sys.modules[name]


class CrossRepoPipelineTests(unittest.TestCase):
    def test_full_rcsw_transition_from_flexural_to_mixed_shear(self):
        save_damage_report = _load_module('MixerCSeg', 'research.report_export', 'save_damage_report')
        build_medcausalx_manifest = _load_module('MixerCSeg', 'research.manifest_export', 'build_medcausalx_manifest')
        validate_report = _load_module('MedCausalX', 'research.structural_evidence', 'validate_report')
        build_prompt = _load_module('MedCausalX', 'research.structural_prompts', 'build_prompt')
        parse_response = _load_module('MedCausalX', 'research.structural_response', 'parse_response')
        verify_hypotheses = _load_module('StructuralVCR', 'research.verification', 'verify_hypotheses')
        analyze = _load_module('StructuralPrognosis', 'research.progression', 'analyze')

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / 'images'
            rep_dir = tmp_path / 'reports'
            img_dir.mkdir()
            rep_dir.mkdir()

            # t0: horizontal flexural crack near wall base
            m0 = [[0.0] * 64 for _ in range(64)]
            for x in range(8, 56):
                m0[52][x] = 1.0
                m0[53][x] = 1.0

            # t1: flexural crack widens + diagonal shear crack appears (mixed_flexural_shear)
            m1 = [row[:] for row in m0]
            for k in range(12, 48):
                m1[k][k] = 1.0
                m1[k][k + 1] = 1.0

            # t2: additional diagonal shear branch (accelerating)
            m2 = [row[:] for row in m1]
            for k in range(14, 46):
                m2[k][63 - k] = 1.0
                m2[k][62 - k] = 1.0

            timestamps = ['2026-01-01T12:00:00Z', '2026-01-11T12:00:00Z', '2026-01-21T12:00:00Z']
            lambdas = [0.78, 0.56, 0.39]
            results_lines = []
            meta_rows = []
            for idx, (mask, ts, lam) in enumerate(zip((m0, m1, m2), timestamps, lambdas)):
                stem = f'rcsw_t{idx}'
                (img_dir / f'{stem}.png').write_bytes(b'synthetic')
                rep = save_damage_report(
                    rep_dir / f'{stem}.json', stem, mask, threshold=0.5,
                    physical_scale_mm_per_pixel=0.5, member_axis_deg=90.0,
                )
                rep['stiffness_proxy'] = {'lambda_k': lam}
                (rep_dir / f'{stem}.json').write_text(json.dumps(rep), encoding='utf-8')
                validate_report(rep)
                prompt = build_prompt(rep, ablation='metrics_and_prompt')
                self.assertIn('FEMA 306 / ASCE 41-23', prompt)

                mech = 'flexure' if idx == 0 else 'mixed_flexural_shear'
                raw_json = json.dumps({
                    'localization': 'Wall base and web.',
                    'characterization': f'Dominant crack type: {rep["crack_profile"]["dominant_crack_type"]}.',
                    'hypotheses': [{
                        'mechanism': mech,
                        'supporting_evidence': 'Edge-wise orientation profile matches mechanism.',
                        'conflicting_evidence': 'None.',
                        'required_evidence': 'Reinforcement detailing and full hysteresis history.',
                    }],
                    'verification': 'Cyclic crack closure caveat applies.',
                    'conclusion': 'Consistent with Stage-2 RCSW damage; expert review required.',
                })
                parsed = parse_response(raw_json)
                results_lines.append(json.dumps({
                    'image_id': stem, 'schema_valid': True,
                    'raw_response': raw_json, 'response': parsed,
                }))
                meta_rows.append({
                    'image_id': stem,
                    'asset_id': 'rcsw-wall-07',
                    'region_id': 'web-base',
                    'observed_at': ts,
                    'imaging_context': {'view_id': 'v1', 'protocol_id': 'p1', 'model_id': 'mixercseg'},
                    'structural_context': {'member_axis_deg': 90.0},
                })

            # Shuffle metadata to verify chronological sorting inside build_downstream_manifests
            meta_path = tmp_path / 'meta.json'
            meta_path.write_text(json.dumps([meta_rows[2], meta_rows[0], meta_rows[1]]), encoding='utf-8')
            results_path = tmp_path / 'results.jsonl'
            results_path.write_text('\n'.join(results_lines) + '\n', encoding='utf-8')

            med_manifest = build_medcausalx_manifest(img_dir, rep_dir)
            self.assertEqual(len(med_manifest), 3)

            vcr_cases, prog_cases = build_downstream_manifests(rep_dir, meta_path, results_jsonl=results_path)
            self.assertEqual(len(vcr_cases), 2)
            self.assertEqual(len(prog_cases), 1)

            # Verify t0 -> t1 catches the flexural -> mixed_flexural_shear mechanism shift
            pair_0 = verify_hypotheses(vcr_cases[0]['previous'], vcr_cases[0]['current'], tolerance_pp=0.5)
            sc = pair_0['temporal_assessment']['comparison']['changes']['structural_changes']
            self.assertTrue(sc['mechanism_shift_flag'])
            self.assertGreater(sc['delta_shear_diagonal_ratio'], 0.25)
            self.assertLess(sc['delta_lambda_k'], 0.0)
            self.assertEqual(pair_0['hypotheses'][0]['causal_verdict'], 'not_established')

            # Verify prognosis trajectory carries lambda_k and fits baseline models
            prog = analyze(prog_cases[0]['inspections'], horizon_days=10)
            self.assertEqual(prog['forecast']['status'], 'baseline_estimate')
            self.assertEqual(prog['physics_forecast']['status'], 'baseline_estimate')
            self.assertEqual([r['lambda_k'] for r in prog['trajectory']], lambdas)

    def test_build_downstream_manifests_drops_invalid_diagnosis(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rep_dir = tmp_path / 'reports'
            rep_dir.mkdir()
            for idx in range(2):
                rep = {
                    'image_id': f'img_{idx}',
                    'score_representation': 'per_image_max_scaled_uint8',
                    'damage': {
                        'mask_width_px': 10, 'mask_height_px': 10, 'threshold': 0.5,
                        'crack_detected': True, 'crack_pixels': 5, 'crack_area_percent': 5.0,
                        'connected_regions_8': 1,
                        'bounding_box': {'x': 0, 'y': 0, 'width_px': 5, 'height_px': 5},
                        'dominant_orientation_deg': 45.0,
                    },
                    'physical_scale_mm_per_pixel': None, 'loading_conditions': None,
                    'material_properties': None, 'inspection_history': None,
                }
                (rep_dir / f'img_{idx}.json').write_text(json.dumps(rep), encoding='utf-8')
            meta = tmp_path / 'meta.json'
            meta.write_text(json.dumps([
                {'image_id': 'img_0', 'asset_id': 'a', 'region_id': 'r', 'observed_at': '2026-01-01T00:00:00Z'},
                {'image_id': 'img_1', 'asset_id': 'a', 'region_id': 'r', 'observed_at': '2026-01-05T00:00:00Z'},
            ]), encoding='utf-8')
            results = tmp_path / 'results.jsonl'
            results.write_text(json.dumps({'image_id': 'img_0', 'schema_valid': False, 'raw_response': 'bad'}) + '\n', encoding='utf-8')
            vcr_cases, _ = build_downstream_manifests(rep_dir, meta, results_jsonl=results)
            self.assertIsNone(vcr_cases[0]['previous']['diagnosis'])


if __name__ == '__main__':
    unittest.main()
