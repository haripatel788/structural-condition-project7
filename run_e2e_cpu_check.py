"""End-to-end CPU-only verification across MixerCSeg -> MedCausalX -> StructuralVCR -> StructuralPrognosis."""
import json
import sys
from pathlib import Path
import tempfile

from build_downstream_manifests import build_downstream_manifests

ROOT = Path(__file__).resolve().parent


def _clear_research_modules():
    for name in list(sys.modules):
        if name == 'research' or name.startswith('research.'):
            del sys.modules[name]


def main():
    # 1. MixerCSeg: analyze synthetic crack masks across 3 longitudinal timestamps + manifest export
    sys.path.insert(0, str(ROOT / 'MixerCSeg'))
    from research.damage_analysis import analyze_damage, analyze_damage_structural, compute_physical_metrics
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

        meta_path = tmp_path / 'metadata.json'
        meta_path.write_text(json.dumps([
            {
                'image_id': f'beam_t{i}',
                'asset_id': 'bridge-girder-01',
                'region_id': 'web-zone-a',
                'observed_at': ts,
                'imaging_context': {'view_id': 'v1', 'protocol_id': 'p1', 'model_id': 'mixercseg-v1'},
            }
            for i, ts in enumerate(timestamps)
        ]), encoding='utf-8')
        vcr_cases, prog_cases = build_downstream_manifests(rep_dir, meta_path)
        assert len(vcr_cases) == 2 and len(prog_cases) == 1

    vcr_out = verify_hypotheses(inspections[-2], inspections[-1], tolerance_pp=0.5)
    assert vcr_out['temporal_assessment']['scenarios'][1]['status'] == 'consistent'
    assert vcr_out['hypotheses'][0]['mechanics_assessment']['overall_consistency'] == 'consistent'
    assert vcr_out['hypotheses'][0]['causal_verdict'] == 'not_established'

    prog_out = analyze(inspections, horizon_days=10)
    assert prog_out['forecast']['status'] == 'baseline_estimate'
    assert prog_out['physics_forecast']['status'] == 'baseline_estimate'
    assert len(prog_out['scenarios']['scenarios']) == 4

    # 5. Stage-2 RCSW mixed flexural + diagonal shear integration check (FEMA 306 + Crack-to-Graph + Reasoning)
    rcsw_mask = [[0.0] * 64 for _ in range(64)]
    for x in range(8, 56):
        rcsw_mask[52][x] = 1.0
        rcsw_mask[53][x] = 1.0
    for k in range(10, 46):
        rcsw_mask[k][k] = 1.0
        rcsw_mask[k][k + 1] = 1.0
    rcsw_struct = analyze_damage_structural(rcsw_mask, threshold=0.5, physical_scale_mm_per_pixel=0.5, member_axis_deg=90.0)
    assert rcsw_struct['crack_profile']['dominant_crack_type'] == 'mixed_flexural_shear'
    rcsw_report = {
        'image_id': 'rcsw_stage2_test',
        'score_representation': 'per_image_max_scaled_uint8',
        'damage': rcsw_struct['damage'],
        'physical_scale_mm_per_pixel': 0.5,
        'loading_conditions': {'cyclic_drift_pct': 1.2},
        'material_properties': {'fc_mpa': 38.0, 'rho_v_pct': 0.39, 'rho_h_pct': 0.31},
        'inspection_history': None,
        'crack_profile': rcsw_struct['crack_profile'],
        'width_metrics': rcsw_struct['width_metrics'],
        'graph_features': rcsw_struct['graph_features'],
        'multifractal_features': rcsw_struct['multifractal_features'],
        'stiffness_proxy': {'lambda_k': 0.58},
    }
    validate_report(rcsw_report)
    rcsw_prompt = build_prompt(rcsw_report, ablation='metrics_and_prompt')
    assert 'FEMA 306 / ASCE 41-23' in rcsw_prompt and 'mixed_flexural_shear' in rcsw_prompt
    rcsw_vlm_json = json.dumps({
        'localization': 'Base horizontal cracks and diagonal web cracks.',
        'characterization': 'Mixed flexural and diagonal shear cracking on Stage-2 RCSW.',
        'hypotheses': [{
            'mechanism': 'shear',
            'supporting_evidence': 'Diagonal shear fraction >= 0.25 with crack width within RC1B limit.',
            'conflicting_evidence': 'Flexural base cracking also present.',
            'required_evidence': 'Reinforcement detailing and full hysteresis history.',
        }],
        'verification': 'Cyclic crack closure may understate width; graph topology remains informative.',
        'conclusion': 'Consistent with mixed flexural-shear Stage-2 RCSW damage; expert review required.',
    })
    rcsw_parsed = parse_response(rcsw_vlm_json)
    rcsw_insp = {
        'asset_id': 'rcsw-wall-01',
        'region_id': 'web-base-zone',
        'observed_at': '2026-01-21T12:00:00Z',
        'damage_report': rcsw_report,
        'imaging_context': {'view_id': 'v1', 'protocol_id': 'p1', 'model_id': 'mixercseg-v1'},
        'structural_context': {'member_axis_deg': 90.0},
        'diagnosis': {
            'image_id': 'rcsw_stage2_test',
            'schema_valid': True,
            'raw_response': rcsw_vlm_json,
            'response': rcsw_parsed,
        },
    }
    rcsw_prev = dict(rcsw_insp, observed_at='2026-01-11T12:00:00Z')
    rcsw_vcr = verify_hypotheses(rcsw_prev, rcsw_insp, tolerance_pp=0.5)
    assert rcsw_vcr['hypotheses'][0]['mechanics_assessment']['fema306_width_check']['status'] == 'consistent'
    assert rcsw_vcr['hypotheses'][0]['mechanics_assessment']['stiffness_check']['status'] == 'consistent'
    assert rcsw_vcr['hypotheses'][0]['mechanics_assessment']['fracture_check']['status'] == 'insufficient_data'

    print(json.dumps({
        'e2e_status': 'PASS',
        'vcr_consistency': vcr_out['hypotheses'][0]['mechanics_assessment']['overall_consistency'],
        'rcsw_dominant_crack_type': rcsw_struct['crack_profile']['dominant_crack_type'],
        'rcsw_fema306_width_status': rcsw_vcr['hypotheses'][0]['mechanics_assessment']['fema306_width_check']['status'],
        'ols_forecast_pp': round(prog_out['forecast']['prediction'], 4),
        'physics_forecast_pp': round(prog_out['physics_forecast']['prediction'], 4),
        'scenarios': {s['scenario']: round(s['projected_coverage_pp'], 4) for s in prog_out['scenarios']['scenarios']},
    }, indent=2))


if __name__ == '__main__':
    main()
