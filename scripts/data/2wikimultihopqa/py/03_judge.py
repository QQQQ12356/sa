#!/usr/bin/env python3
"""Independent dataset launcher; edit the matching Bash file."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from search_comp.experiments.qa_entry import JUDGE_SCHEMA as SCHEMA

if __name__ == "__main__":
    from search_comp.experiments.trajectory_collection import judge_collection
    from search_comp.experiments.trajectory_entry import run_entry
    run_entry(__file__, SCHEMA, judge_collection, expected_source='2wikimultihopqa-deepseek-trajectories')
