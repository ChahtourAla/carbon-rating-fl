"""Check exact seed coverage and completion without loading test features."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 123, 2026, 777, 1001]

def require(condition, message):
    if not condition:
        raise ValueError(message)

def prepared():
    config = json.loads((ROOT / 'configs/experiment_execution_v6.json').read_text())
    frame = pd.read_csv(ROOT / config['split_registry'])
    require(set(frame.split_seed) == set(SEEDS), 'Unexpected split seeds')
    for seed in SEEDS:
        rows = frame[frame.split_seed.eq(seed)]
        require(not rows.project_group_id.duplicated().any(), f'Duplicate/overlapping groups: {seed}')
        require(set(rows.split) == {'train', 'validation', 'test'}, f'Missing split: {seed}')
        for split in ['train', 'validation', 'test']:
            part = rows[rows.split.eq(split)]
            require(set(part.resolved_target_tier.astype(int)) == {1, 2, 3}, f'Missing human tier: {seed}/{split}')
        require((ROOT / config['preprocessing_root'] / f'seed_{seed}/preprocessor.joblib').is_file(), f'Missing preprocessor: {seed}')
    print(frame.groupby(['split_seed','split','resolved_target_tier']).size().to_string())

def trained(run):
    groups = {
        'centralized': ['logistic_regression','random_forest','lightgbm','catboost','xgboost'],
        'local': ['calyx','bezero','sylvera'],
        'cadt_ablations': ['human_only','human_raw_cadt','human_filtered_cadt','human_weighted_cadt','human_filtered_weighted_cadt'],
        'reliability_component_ablations': ['remove_domain_similarity','remove_metadata_completeness','remove_registry_recognition','remove_methodology_availability_recognition','remove_date_availability_validity','equal_coefficients','existing_coefficients'],
        'coefficient_sensitivity': ['current_coefficients','equal_coefficients','higher_domain_emphasis','higher_completeness_emphasis','reduced_metadata_indicator_emphasis'],
        'cadt': ['final_confidence_reliability_aware'],
    }
    catalog = json.loads((ROOT/'configs/cadt_threshold_candidates_v1.json').read_text())
    groups['cadt_threshold_candidates'] = [c['candidate_id'] for c in catalog['candidates']]
    for family, methods in groups.items():
        for method in methods:
            for seed in SEEDS:
                path = run/f'selection/{family}/{method}/seed_{seed}/frozen/frozen_configuration.json'
                require(path.is_file(), f'Missing training artifact: {path}')
    for strategy in ['fedxgb_bagging','fedxgb_cyclic']:
        for seed in SEEDS:
            policy = run/f'selection/federated_search/agency/{strategy}/seed_{seed}/selected_federated_policy.json'
            require(policy.is_file(), f'Missing selection: {policy}')
            for partition in ['iid','dirichlet_alpha_1_0','dirichlet_alpha_0_5','dirichlet_alpha_0_1']:
                path = run/f'selection/federated_controlled/{partition}/{strategy}/seed_{seed}/frozen/frozen_configuration.json'
                require(path.is_file(), f'Missing controlled run: {path}')
    for name in ['cadt_threshold_selection','final_cadt_method_manifest','resolved_final_cadt_policy']:
        require((run/f'frozen_policies/{name}.json').is_file(), f'Missing frozen policy: {name}')
    for seed in SEEDS:
        path = run/f'cadt_predictions/seed_{seed}/calibration_selection_report.json'
        require(path.is_file(), f'Missing CADT calibration report: {seed}')
    print('All five-seed training stages present.')

def final(run):
    manifest = json.loads((run/'final_evaluation_manifest_v6.json').read_text())
    require(manifest['configuration_count'] == 120, 'Expected 120 final configurations')
    for row in manifest['configurations']:
        directory = run/'final'/row['experiment_family']/row['method']/row['partition']/f"seed_{row['seed']}"
        result = json.loads((directory/'final_test_result.json').read_text())
        access = json.loads((directory/'final_test_access_log.json').read_text())
        require(result['seed'] == row['seed'] and result['model_sha256'] == row['model_sha256'], f'Final identity mismatch: {directory}')
        require(access['authorized'] is True, f'Missing authorization record: {directory}')
    require(len(list((run/'final').rglob('final_test_result.json'))) == 120, 'Unexpected final-result count')
    print('120 final results and access logs verified.')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['prepared','trained','final'], required=True)
    p.add_argument('--run-root', type=Path)
    a = p.parse_args()
    if a.phase == 'prepared':
        prepared()
    else:
        require(a.run_root is not None, '--run-root required')
        globals()[a.phase](a.run_root.resolve())
