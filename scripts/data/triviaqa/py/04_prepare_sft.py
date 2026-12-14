#!/usr/bin/env python3
"""Independent dataset launcher; edit the matching Bash file."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from search_comp.experiments.qa_entry import QA_PREPARE_SCHEMA as SCHEMA

if __name__ == "__main__":
    from search_comp.experiments.data import prepare_dataset
    from search_comp.experiments.trajectory_entry import run_entry
    run_entry(__file__, SCHEMA, prepare_dataset, dataset_name='triviaqa-deepseek-trajectories', source='triviaqa-deepseek-trajectories', snapshot_dir=None, correctness="Correct", observations="any", offline=True)
