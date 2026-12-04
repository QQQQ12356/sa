#!/usr/bin/env python3
"""执行适配器；只编辑同名 SH 参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

SCHEMA = {'DATASET_DIR': {'env': 'SA_DATASET_DIR', 'type': 'str'},
          'SPLIT': {'env': 'SA_SPLIT', 'type': 'str'},
          'ERROR_METRIC': {'env': 'SA_ERROR_METRIC', 'type': 'str'},
          'BUCKETS': {'env': 'SA_BUCKETS', 'type': 'list'},
          'SCORE_DIR': {'env': 'SA_SCORE_DIR', 'type': 'optional'}}

if __name__ == '__main__':
    from search_comp.experiments.shell_config import load_settings
    from search_comp.experiments.runtime import job, path, stamp
    from search_comp.workflows.trajectory_bucket_report import bucket_report, write_report
    settings = load_settings(__file__, SCHEMA)
    dataset = path(settings['DATASET_DIR'])
    score_dir = path(settings['SCORE_DIR']) if settings['SCORE_DIR'] else None
    report = bucket_report(dataset, split=settings['SPLIT'], metric=settings['ERROR_METRIC'],
                           buckets=settings['BUCKETS'], score_dir=score_dir)
    folder = dataset if dataset.is_dir() else dataset.parent
    with job(folder / 'reports' / stamp('error_buckets'), 'trajectory_bucket_report', settings) as output:
        filename = write_report(report, output)
        print(f'JSON: {filename}\nCSV: {output / "error_buckets.csv"}', flush=True)
        for row in report.get('scores', report['dataset']):
            print(row, flush=True)
