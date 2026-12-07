#!/usr/bin/env python3
"""执行适配器；只编辑同名 SH 中的参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from search_comp.experiments.trajectory_entry import JUDGE_SCHEMA as SCHEMA, run_entry

if __name__ == "__main__":
    from search_comp.experiments.trajectory_collection import judge_collection
    from search_comp.data.collected import MUSIQUE_SOURCE
    run_entry(__file__, SCHEMA, judge_collection, expected_source=MUSIQUE_SOURCE)
