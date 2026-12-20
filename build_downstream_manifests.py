"""Merge MixerCSeg damage_reports, MedCausalX results.jsonl, and metadata into StructuralVCR / StructuralPrognosis manifests."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def _load_reports(reports_dir):
    reports = {}
    for path in sorted(Path(reports_dir).glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        image_id = data.get('image_id')
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError(f'Missing image_id in {path}')
        reports[image_id] = data
    if not reports:
        raise ValueError(f'No JSON reports found in {reports_dir}')
    return reports


def _load_diagnoses(results_jsonl):
    if results_jsonl is None:
        return {}
    diagnoses = {}
    for line in Path(results_jsonl).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        diagnoses[row['image_id']] = row
    return diagnoses


def build_downstream_manifests(reports_dir, metadata_path, results_jsonl=None,
                               tolerance_pp=0.5, horizon_days=10.0):
    """Build StructuralVCR pair manifest and StructuralPrognosis series manifest."""
    reports = _load_reports(reports_dir)
    diagnoses = _load_diagnoses(results_jsonl)
    metadata_rows = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    if not isinstance(metadata_rows, list) or not metadata_rows:
        raise ValueError('Metadata JSON must be a nonempty array')

    grouped = defaultdict(list)
    for meta in metadata_rows:
        img_id = meta['image_id']
        if img_id not in reports:
            raise ValueError(f'Missing MixerCSeg report for image_id={img_id}')
        diag = diagnoses.get(img_id)
        if diag is not None and diag.get('schema_valid') is not True:
            diag = None
        record = {
            'asset_id': meta['asset_id'],
            'region_id': meta['region_id'],
            'observed_at': meta['observed_at'],
            'damage_report': reports[img_id],
            'imaging_context': meta.get('imaging_context'),
            'structural_context': meta.get('structural_context'),
            'diagnosis': diag,
        }
        grouped[(meta['asset_id'], meta['region_id'])].append(record)

    vcr_cases = []
    prognosis_cases = []
    for (asset_id, region_id), records in sorted(grouped.items()):
        ordered = sorted(records, key=lambda r: r['observed_at'])
        for idx in range(len(ordered) - 1):
            vcr_cases.append({
                'case_id': f'{asset_id}_{region_id}_pair_{idx}',
                'previous': ordered[idx],
                'current': ordered[idx + 1],
                'tolerance_pp': tolerance_pp,
            })
        if len(ordered) >= 2:
            prognosis_cases.append({
                'case_id': f'{asset_id}_{region_id}',
                'inspections': ordered,
                'horizon_days': horizon_days,
            })

    return vcr_cases, prognosis_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports-dir', type=Path, required=True)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--results-jsonl', type=Path, default=None)
    parser.add_argument('--vcr-out', type=Path, required=True)
    parser.add_argument('--prognosis-out', type=Path, required=True)
    parser.add_argument('--tolerance-pp', type=float, default=0.5)
    parser.add_argument('--horizon-days', type=float, default=10.0)
    args = parser.parse_args()

    vcr_cases, prognosis_cases = build_downstream_manifests(
        args.reports_dir,
        args.metadata,
        results_jsonl=args.results_jsonl,
        tolerance_pp=args.tolerance_pp,
        horizon_days=args.horizon_days,
    )
    args.vcr_out.parent.mkdir(parents=True, exist_ok=True)
    args.prognosis_out.parent.mkdir(parents=True, exist_ok=True)
    args.vcr_out.write_text(json.dumps(vcr_cases, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    args.prognosis_out.write_text(json.dumps(prognosis_cases, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'vcr_cases': len(vcr_cases), 'prognosis_cases': len(prognosis_cases)}, indent=2))


if __name__ == '__main__':
    main()
