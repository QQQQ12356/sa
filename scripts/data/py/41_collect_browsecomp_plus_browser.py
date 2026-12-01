#!/usr/bin/env python3
"""执行适配器；只编辑同名 SH 中的参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from search_comp.experiments.trajectory_entry import BROWSER_COLLECT_SCHEMA as SCHEMA, run_entry

if __name__ == "__main__":
    from search_comp.experiments.trajectory_collection import collect
    run_entry(__file__, SCHEMA, collect, mode="qwen-native", prompt_data=None,
              tokenizer_path=None, snippet_tokenizer_path=None, snippet_tokens=512, read_tokens=4096)
