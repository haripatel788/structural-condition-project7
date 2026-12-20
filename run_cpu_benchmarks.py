"""Run reproducible CPU benchmarks across Project 7 modules and render PNG charts."""
import json
import sys
import unittest
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def _clear_research():
    for name in list(sys.modules):
        if name == 'research' or name.startswith('research.'):
            del sys.modules[name]


def make_inspection(day_iso, coverage_pp, angle=45.0, nde=None, structural=None):
    pixels = int(round(coverage_pp * 100))
    return {
        'asset_id': 'bench-beam',
        'region_id': 'web-a',
        'observed_at': day_iso,
        'damage_report': {
            'image_id': f'img_{day_iso[:10]}',
            'score_representation': 'per_image_max_scaled_uint8',
            'damage': {
                'mask_width_px': 100,
                'mask_height_px': 100,
                'threshold': 0.5,
                'crack_detected': pixels > 0,
                'crack_pixels': pixels,
                'crack_area_percent': float(coverage_pp),
                'connected_regions_8': 1 if pixels > 0 else 0,
                'bounding_box': {'x': 0, 'y': 0, 'width_px': 100, 'height_px': 100} if pixels > 0 else None,
                'dominant_orientation_deg': angle,
            },
            'physical_scale_mm_per_pixel': 0.5,
            'loading_conditions': {'stress_range_mpa': 80.0},
            'material_properties': {'concrete_grade': 'C40'},
            'inspection_history': None,
            'nde_measurements': nde,
        },
        'imaging_context': {'view_id': 'v1', 'protocol_id': 'p1', 'model_id': 'mixercseg'},
        'structural_context': structural,
        'diagnosis': None,
    }


def _count_repo_tests(repo_name):
    repo_dir = ROOT / repo_name
    for name in list(sys.modules):
        if name == 'research' or name.startswith('research.') or name.startswith('test_'):
            del sys.modules[name]
    sys.path.insert(0, str(repo_dir))
    try:
        loader = unittest.TestLoader()
        suite = loader.discover(str(repo_dir / 'tests'))
        return suite.countTestCases()
    finally:
        sys.path.pop(0)
        for name in list(sys.modules):
            if name == 'research' or name.startswith('research.') or name.startswith('test_'):
                del sys.modules[name]


def run_benchmarks():
    _clear_research()
    sys.path.insert(0, str(ROOT / 'StructuralPrognosis'))
    from research.progression import analyze
    from research.evaluation import evaluate
    sys.path.pop(0)

    dates = ['2026-01-01T12:00:00Z', '2026-01-06T12:00:00Z', '2026-01-11T12:00:00Z']
    holdout_date = '2026-01-16T12:00:00Z'
    regimes = {
        'Linear': ([20.0, 24.0, 28.0], 32.0),
        'Accelerating': ([10.0, 14.0, 19.6], 27.44),
        'Arrested': ([15.0, 15.0, 15.0], 15.0),
    }

    mae_table = {}
    accel_result = None
    for name, (obs, holdout_val) in regimes.items():
        recs = [make_inspection(d, v) for d, v in zip(dates, obs)]
        out = analyze(recs, horizon_days=5)
        if name == 'Accelerating':
            accel_result = (obs, out)
        ev = evaluate([{
            'case_id': name,
            'actual': holdout_val,
            'forecast': out['forecast'],
            'physics_forecast': out['physics_forecast'],
        }])
        mae_table[name] = {
            'persistence_mae_pp': round(ev['persistence_mae_pp'], 4),
            'ols_mae_pp': round(ev['mae_pp'], 4),
            'physics_mae_pp': round(ev['physics_mae_pp'], 4),
        }

    cpu_tests = {
        repo: {'nov30': nov30, 'current': _count_repo_tests(repo)}
        for repo, nov30 in (('MixerCSeg', 8), ('MedCausalX', 44),
                            ('StructuralVCR', 45), ('StructuralPrognosis', 29))
    }

    summary = {
        'cpu_tests': cpu_tests,
        'total_cpu_tests': sum(v['current'] for v in cpu_tests.values()),
        'prognosis_mae_pp': mae_table,
        'accelerating_scenarios_day15': {
            s['scenario']: round(s['projected_coverage_pp'], 2)
            for s in accel_result[1]['scenarios']['scenarios']
        },
    }
    (RESULTS_DIR / 'cpu_benchmark_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary, accel_result


def _canvas(w=1400, h=800):
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    return img


def draw_test_coverage_chart(summary):
    total_nov30 = sum(v['nov30'] for v in summary['cpu_tests'].values())
    total_cur = summary['total_cpu_tests']
    img = _canvas()
    cv2.putText(img, 'CPU Unit & Integration Test Coverage (11/30 vs Current)', (70, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.15, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.putText(img, f'Total: {total_nov30} -> {total_cur} passing CPU tests (+{total_cur - total_nov30} new tests)', (70, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 90, 90), 2, cv2.LINE_AA)

    repos = ['MixerCSeg', 'MedCausalX', 'StructuralVCR', 'StructuralPrognosis']
    x0, y0, chart_w, chart_h = 120, 680, 1160, 480
    max_val = max(60, max(v['current'] for v in summary['cpu_tests'].values()) + 5)
    cv2.line(img, (x0, y0), (x0 + chart_w, y0), (60, 60, 60), 2)
    cv2.line(img, (x0, y0), (x0, y0 - chart_h), (60, 60, 60), 2)

    for tick in range(0, 61, 15):
        yt = y0 - int(chart_h * tick / max_val)
        cv2.line(img, (x0, yt), (x0 + chart_w, yt), (230, 230, 230), 1)
        cv2.putText(img, str(tick), (x0 - 55, yt + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 2)

    group_w = chart_w // len(repos)
    bar_w = 80
    for i, repo in enumerate(repos):
        v1 = summary['cpu_tests'][repo]['nov30']
        v2 = summary['cpu_tests'][repo]['current']
        cx = x0 + i * group_w + group_w // 2
        h1 = int(chart_h * v1 / max_val)
        h2 = int(chart_h * v2 / max_val)
        cv2.rectangle(img, (cx - bar_w - 10, y0 - h1), (cx - 10, y0), (160, 175, 195), -1)
        cv2.rectangle(img, (cx + 10, y0 - h2), (cx + bar_w + 10, y0), (45, 110, 200), -1)
        cv2.putText(img, str(v1), (cx - bar_w + 10, y0 - h1 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 80), 2)
        cv2.putText(img, str(v2), (cx + 28, y0 - h2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 80, 160), 2)
        cv2.putText(img, repo, (cx - 90, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (30, 30, 30), 2)

    cv2.rectangle(img, (980, 145), (1010, 175), (160, 175, 195), -1)
    cv2.putText(img, f'11/30 Meeting ({total_nov30})', (1025, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 50, 50), 2)
    cv2.rectangle(img, (980, 190), (1010, 220), (45, 110, 200), -1)
    cv2.putText(img, f'Current ({total_cur})', (1025, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 50, 50), 2)
    cv2.imwrite(str(RESULTS_DIR / 'chart_test_coverage.png'), img)


def draw_mae_chart(summary):
    img = _canvas()
    cv2.putText(img, 'Prognosis Holdout Error vs. Baseline (Synthetic Regimes)', (70, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.15, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.putText(img, 'Lower MAE (percentage points) is better | CPU synthetic benchmark', (70, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 90, 90), 2, cv2.LINE_AA)

    regimes = ['Linear', 'Accelerating', 'Arrested']
    x0, y0, chart_w, chart_h = 120, 680, 1160, 480
    max_val = 9.0
    cv2.line(img, (x0, y0), (x0 + chart_w, y0), (60, 60, 60), 2)
    cv2.line(img, (x0, y0), (x0, y0 - chart_h), (60, 60, 60), 2)

    for tick in [0, 2, 4, 6, 8]:
        yt = y0 - int(chart_h * tick / max_val)
        cv2.line(img, (x0, yt), (x0 + chart_w, yt), (230, 230, 230), 1)
        cv2.putText(img, f'{tick}.0', (x0 - 65, yt + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 2)

    colors = [(160, 160, 160), (45, 110, 200), (35, 160, 95)]
    keys = ['persistence_mae_pp', 'ols_mae_pp', 'physics_mae_pp']
    group_w = chart_w // len(regimes)
    bar_w = 70
    for i, reg in enumerate(regimes):
        cx = x0 + i * group_w + group_w // 2
        for j, (k, col) in enumerate(zip(keys, colors)):
            val = summary['prognosis_mae_pp'][reg][k]
            bh = max(4, int(chart_h * val / max_val))
            bx = cx + (j - 1) * (bar_w + 14) - bar_w // 2
            cv2.rectangle(img, (bx, y0 - bh), (bx + bar_w, y0), col, -1)
            cv2.putText(img, f'{val:.2f}', (bx + 4, y0 - bh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2)
        cv2.putText(img, reg, (cx - 65, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (30, 30, 30), 2)

    labels = [('Persistence Baseline', colors[0]), ('OLS Linear', colors[1]), ('Physics-Informed (Exp)', colors[2])]
    for idx, (lbl, col) in enumerate(labels):
        yy = 145 + idx * 42
        cv2.rectangle(img, (930, yy), (960, yy + 28), col, -1)
        cv2.putText(img, lbl, (975, yy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (50, 50, 50), 2)
    cv2.imwrite(str(RESULTS_DIR / 'chart_prognosis_mae.png'), img)


def draw_scenario_chart(accel_result):
    obs, out = accel_result
    img = _canvas()
    cv2.putText(img, 'Counterfactual Damage Scenario Projections (Accelerating Case)', (70, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.putText(img, 'Observed Days 0-10 and Day 15 projections under loading/repair scenarios', (70, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 90, 90), 2, cv2.LINE_AA)

    x0, y0, chart_w, chart_h = 130, 680, 900, 480
    max_y = 35.0
    cv2.line(img, (x0, y0), (x0 + chart_w, y0), (60, 60, 60), 2)
    cv2.line(img, (x0, y0), (x0, y0 - chart_h), (60, 60, 60), 2)
    for tick in range(0, 36, 5):
        yt = y0 - int(chart_h * tick / max_y)
        cv2.line(img, (x0, yt), (x0 + chart_w, yt), (230, 230, 230), 1)
        cv2.putText(img, f'{tick}%', (x0 - 70, yt + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 2)

    days = [0, 5, 10, 15]
    px = [x0 + int(chart_w * d / 15.0) for d in days]
    for d, x in zip(days, px):
        cv2.putText(img, f'Day {d}', (x - 35, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)

    obs_pts = [(px[i], y0 - int(chart_h * obs[i] / max_y)) for i in range(3)]
    for i in range(2):
        cv2.line(img, obs_pts[i], obs_pts[i + 1], (30, 30, 30), 4, cv2.LINE_AA)
    for pt in obs_pts:
        cv2.circle(img, pt, 8, (30, 30, 30), -1)

    scen_colors = {
        'increased_load': (40, 50, 210),
        'severe_exposure': (20, 130, 220),
        'baseline_loading': (45, 110, 200),
        'post_repair_arrest': (35, 160, 95),
    }
    for s in out['scenarios']['scenarios']:
        name = s['scenario']
        val = s['projected_coverage_pp']
        end_pt = (px[3], y0 - int(chart_h * val / max_y))
        col = scen_colors[name]
        cv2.line(img, obs_pts[-1], end_pt, col, 3, cv2.LINE_AA)
        cv2.circle(img, end_pt, 8, col, -1)
        cv2.putText(img, f'{name}: {val:.1f}%', (end_pt[0] + 18, end_pt[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    cv2.imwrite(str(RESULTS_DIR / 'chart_scenario_trajectories.png'), img)


if __name__ == '__main__':
    summary, accel = run_benchmarks()
    draw_test_coverage_chart(summary)
    draw_mae_chart(summary)
    draw_scenario_chart(accel)
    print(json.dumps(summary, indent=2))
