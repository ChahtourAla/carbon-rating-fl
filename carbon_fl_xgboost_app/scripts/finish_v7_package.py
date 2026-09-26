"""Finish the report archive only after all expected outputs exist."""
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from check_v7_readiness import final, require

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-root', type=Path, required=True)
    run = p.parse_args().run_root.resolve()
    final(run)
    package = run/'paper_results_v7'
    plots = list((run/'validation_report_v7/plots').glob('*.png'))
    require(len(plots) == 19, f'Expected 19 validation plots, found {len(plots)}')
    require(len(list((package/'figures').glob('*.png'))) >= 5, 'Missing final/study plots')
    shutil.copytree(run/'validation_report_v7', package/'validation_report_v7')
    shutil.copytree(run/'frozen_policies', package/'frozen_policies')
    coverage = package/'cadt_coverage'
    coverage.mkdir()
    for seed in [42,123,2026,777,1001]:
        for name in ['prediction_summary.json','calibration_selection_report.json']:
            shutil.copy2(run/f'cadt_predictions/seed_{seed}'/name, coverage/f'seed_{seed}_{name}')
    shutil.make_archive(str(package), 'zip', root_dir=package)
    (run/'COMPLETED.json').write_text(json.dumps({'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'final_evaluations':120, 'validation_plots':len(plots), 'archive':str(package.with_suffix('.zip'))}, indent=2)+'\n')
    print(f'Complete: {package}.zip')

if __name__ == '__main__':
    main()
