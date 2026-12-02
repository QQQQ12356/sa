#!/usr/bin/env python3
"""Export a frozen Plain or baseline question selection or verify completed-run alignment."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from search_comp.experiments.shell_config import load_settings

SCHEMA = {
    'ACTION': {'env': 'SA_ACTION', 'type': 'str'},
    'SOURCE_EVALUATION_DIR': {'env': 'SA_SOURCE_EVALUATION_DIR', 'type': 'str'},
    'TARGET_EVALUATION_DIR': {'env': 'SA_TARGET_EVALUATION_DIR', 'type': 'optional'},
    'OUTPUT_FILE': {'env': 'SA_OUTPUT_FILE', 'type': 'str'},
}

if __name__ == '__main__':
    from search_comp.evaluation.question_selection import export_selection, compare_selections

    settings = load_settings(__file__, SCHEMA)
    if not settings['SOURCE_EVALUATION_DIR'].strip():
        raise ValueError('填写 SA_SOURCE_EVALUATION_DIR：export 支持已完成的 Plain/baseline 评测，compare 源须为 Plain')
    if settings['ACTION'] == 'export':
        if not settings['OUTPUT_FILE'].strip():
            raise ValueError('填写 SA_OUTPUT_FILE，清单不可覆盖')
        result = export_selection(settings['SOURCE_EVALUATION_DIR'], settings['OUTPUT_FILE'])
    elif settings['ACTION'] == 'compare':
        if not settings['TARGET_EVALUATION_DIR']:
            raise ValueError('compare 须填写 SA_TARGET_EVALUATION_DIR')
        result = compare_selections(settings['SOURCE_EVALUATION_DIR'], settings['TARGET_EVALUATION_DIR'])
    else:
        raise ValueError('SA_ACTION 须为 export 或 compare')
    print(json.dumps(result, ensure_ascii=False, indent=2))
