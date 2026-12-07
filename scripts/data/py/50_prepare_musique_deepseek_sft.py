#!/usr/bin/env python3
"""执行适配器；只编辑同名 SH 中的参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from search_comp.experiments.trajectory_entry import PREPARE_SCHEMA as SCHEMA, run_entry

if __name__ == "__main__":
    from search_comp.experiments.data import prepare_dataset
    from search_comp.data.collected import MUSIQUE_SOURCE as SOURCE
    run_entry(__file__, SCHEMA, prepare_dataset, dataset_name=SOURCE, source=SOURCE,
              snapshot_dir=None, correctness="Correct", observations="any", offline=True)
