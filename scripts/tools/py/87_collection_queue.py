#!/usr/bin/env python3
"""执行适配器；参数只在同名 SH 文件中修改。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

SCHEMA = {'COLLECTION_DIR': {'env': 'SA_COLLECTION_DIR', 'type': 'str'},
          'CANDIDATE_ORDER': {'env': 'SA_CANDIDATE_ORDER', 'type': 'str'},
          'RETRY_FAILED': {'env': 'SA_RETRY_FAILED', 'type': 'bool'},
          'APPLY_MIGRATION': {'env': 'SA_APPLY_MIGRATION', 'type': 'bool'},
          'TARGET_COUNT': {'env': 'SA_TARGET_COUNT', 'type': 'int'}}

if __name__ == '__main__':
    from search_comp.experiments.trajectory_entry import run_entry
    from search_comp.experiments.collection_queue import preview_collection
    run_entry(__file__, SCHEMA, preview_collection)
