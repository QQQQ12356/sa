#!/usr/bin/env python3
"""Independent dataset launcher; edit the matching Bash file."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from search_comp.experiments.trajectory_entry import MUSIQUE_QUESTIONS_SCHEMA as SCHEMA, run_entry

if __name__ == "__main__":
    from search_comp.experiments.musique_deepseek import prepare_questions
    run_entry(__file__, SCHEMA, prepare_questions)
