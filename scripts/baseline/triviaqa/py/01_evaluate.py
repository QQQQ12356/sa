#!/usr/bin/env python3
"""Independent dataset launcher; edit the matching Bash file."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from search_comp.experiments.qa_entry import evaluation_schema, evaluate_dataset
SCHEMA = evaluation_schema('baseline', 'triviaqa')

if __name__ == "__main__":
    evaluate_dataset(method='baseline', dataset='triviaqa', filename=__file__, schema=SCHEMA)
