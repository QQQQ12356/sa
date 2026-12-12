#!/usr/bin/env python3
"""Independent dataset launcher; edit the matching Bash file."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from search_comp.experiments.training_entry import training_schema
SCHEMA = training_schema('beacon')

if __name__ == "__main__":
    from search_comp.experiments.shell_config import load_settings
    from search_comp.experiments.training import train
    train(method='beacon', **{k.lower(): v for k, v in load_settings(__file__, SCHEMA).items()})
