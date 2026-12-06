"""End-to-end CPU-only verification across MixerCSeg -> MedCausalX -> StructuralVCR -> StructuralPrognosis."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _clear_research_modules():
    for name in list(sys.modules):
        if name == 'research' or name.startswith('research.'):
            del sys.modules[name]


def main():
    # 1. MixerCSeg: analyze synthetic crack masks across 3 longitudinal timestamps + manifest export
    sys.path.insert(0, str(ROOT / 'MixerCSeg'))
    from research.damage_analysis import analyze_damage, compute_physical_metrics
    from research.manifest_export import build_medcausalx_manifest
    sys.path.pop(0)
    _clear_research_modules()

    # 2. MedCausalX: validate NDE-enriched reports, build S-D-M-V prompts, validate mocked VLM output
    sys.path.insert(0, str(ROOT / 'MedCausalX'))
    from research.structural_evidence import validate_report
    from research.structural_prompts import build_prompt
    from research.structural_response import parse_response
    sys.path.pop(0)
    _clear_research_modules()

    # 3. StructuralVCR: temporal comparison + mechanics/NDE verification
    sys.path.insert(0, str(ROOT / 'StructuralVCR'))
    from research.verification import verify_hypotheses
    sys.path.pop(0)
    _clear_research_modules()

    # 4. StructuralPrognosis: trajectory, pseudotime, OLS + physics-informed forecast, scenarios
    sys.path.insert(0, str(ROOT / 'StructuralPrognosis'))
    from research.progression import analyze
    sys.path.pop(0)

    timestamps = ['2026-01-01T12:00:00Z', '2026-01-11T12:00:00Z', '2026-01-21T12:00:00Z']
    pixel_counts = [5, 7, 10]
    inspections = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        img_dir = tmp_path / 'images'
        rep_dir = tmp_path / 'damage_reports'
        img_dir.mkdir()
        rep_dir.mkdir()

        for idx, (ts, count) in enumerate(zip(timestamps, pixel_counts)):
            mask = [[0.0] * 10 for _ in range(10)]
            for k in range(count):
                mask[k][k] = 1.0
            damage = analyze_damage(mask, threshold=0.5)
            phys = compute_physical_metrics(damage, physical_scale_mm_per_pixel=0.5)
            assert phys['crack_area_mm2'] > 0

            stem = f'beam_t{idx}'
            (img_dir / f'{stem}.png').write_bytes(b'synthetic')
            report = {
                'image_id': stem,
                'score_representation': 'per_image_max_scaled_uint8',
                'damage': damage,
                'physical_scale_mm_per_pixel': 0.5,
                'loading_conditions': {'stress_range_mpa': 80.0},
                'material_properties': {'concrete_grade': 'C40'},
                'inspection_history': None,
                'nde_measurements': {'ultrasonic_pulse_velocity_mps': 3400.0},
            }
            (rep_dir / f'{stem}.json').write_text(json.dumps(report), encoding='utf-8')
            validate_report(report)
            prompt = build_prompt(report, ablation='metrics_and_prompt')
            assert 'ultrasonic_pulse_velocity_mps' in prompt

            mock_vlm_json = json.dumps({
                'localization': 'Diagonal trace across beam web face.',
                'characterization': f'{count}% diagonal crack coverage at 45 deg.',
                'hypotheses': [{
                    'mechanism': 'shear',
                    'supporting_evidence': '45-deg orientation relative to horizontal beam axis.',
                    'conflicting_evidence': 'None observed in synthetic mask.',
                    'required_evidence': 'Reinforcement details and full load history.',
                }],
                'verification': 'Require stirrup spacing and shear-force envelope.',
                'conclusion': 'Consistent with diagonal shear; causal confirmation pending expert review.',
            })
            parsed = parse_response(mock_vlm_json)
            inspections.append({
                'asset_id': 'bridge-girder-01',
                'region_id': 'web-zone-a',
                'observed_at': ts,
                'damage_report': report,
                'imaging_context': {'view_id': 'v1', 'protocol_id': 'p1', 'model_id': 'mixercseg-v1'},
                'structural_context': {
                    'member_axis_deg': 0.0,
                    'stress_range_mpa': 80.0,
                    'threshold_delta_k_mpa_sqrt_m': 5.0,
                },
                'diagnosis': {
                    'image_id': stem,
                    'schema_valid': True,
                    'raw_response': mock_vlm_json,
                    'response': parsed,
                },
            })

        manifest = build_medcausalx_manifest(img_dir, rep_dir)
        assert len(manifest) == 3

    vcr_out = verify_hypotheses(inspections[-2], inspections[-1], tolerance_pp=0.5)
    assert vcr_out['temporal_assessment']['scenarios'][1]['status'] == 'consistent'
    assert vcr_out['hypotheses'][0]['mechanics_assessment']['overall_consistency'] == 'consistent'
    assert vcr_out['hypotheses'][0]['causal_verdict'] == 'not_established'

    prog_out = analyze(inspections, horizon_days=10)
    assert prog_out['forecast']['status'] == 'baseline_estimate'
    assert prog_out['physics_forecast']['status'] == 'baseline_estimate'
    assert len(prog_out['scenarios']['scenarios']) == 4

    print(json.dumps({
        'e2e_status': 'PASS',
        'vcr_consistency': vcr_out['hypotheses'][0]['mechanics_assessment']['overall_consistency'],
        'ols_forecast_pp': round(prog_out['forecast']['prediction'], 4),
        'physics_forecast_pp': round(prog_out['physics_forecast']['prediction'], 4),
        'scenarios': {s['scenario']: round(s['projected_coverage_pp'], 4) for s in prog_out['scenarios']['scenarios']},
    }, indent=2))


if __name__ == '__main__':
    main()
