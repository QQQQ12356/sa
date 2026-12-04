#!/usr/bin/env python3
"""执行适配器；只编辑同名 SH 参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

SCHEMA = {'DATASET_DIR': {'env': 'SA_DATASET_DIR', 'type': 'str'},
          'PROFILE': {'env': 'SA_PROFILE', 'type': 'str'},
          'REASON': {'env': 'SA_REASON', 'type': 'str'}}

if __name__ == '__main__':
    from search_comp.experiments.shell_config import load_settings
    from search_comp.workflows.legacy_trajectory_zero import assume_legacy_zero
    settings = load_settings(__file__, SCHEMA)
    assume_legacy_zero(**{name.lower(): value for name, value in settings.items()})
