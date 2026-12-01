#!/usr/bin/env python3
"""Check baseline protocols without loading models, Java, or indexes."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from search_comp.experiments.shell_config import load_settings

SCHEMA = {'TEST_PATTERNS': {'env': 'SA_TEST_PATTERNS', 'type': 'list'}}

if __name__ == '__main__':
    settings = load_settings(__file__, SCHEMA)
    raise SystemExit(subprocess.call([sys.executable, '-m', 'pytest', '-q',
                                     *settings['TEST_PATTERNS']], cwd=str(ROOT)))
