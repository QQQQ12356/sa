#!/usr/bin/env python3
"""Pinned, resumable wiki18 resource; configure the matching Bash launcher."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

SCHEMA = {name: {'env': 'SA_' + (name if name == 'OUTPUT_DIR' else 'DOWNLOAD_' + name), 'type': kind} for name, kind in {
    'OUTPUT_DIR': 'str', 'ENGINE': 'str', 'CONNECTIONS': 'int',
    'ATTEMPTS': 'int', 'ENDPOINT': 'str'}.items()}
SCHEMA['ENVIRONMENT__HF_HUB_OFFLINE'] = {'env': 'HF_HUB_OFFLINE', 'type': 'str'}

if __name__ == '__main__':
    from search_comp.experiments.trajectory_entry import run_entry
    from search_comp.offline.wiki18 import download_wiki18
    run_entry(__file__, SCHEMA, download_wiki18)
