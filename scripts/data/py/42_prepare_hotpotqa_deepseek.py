#!/usr/bin/env python3
"""HotpotQA DeepSeek 入口；只编辑同名 SH 中的参数。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from search_comp.experiments.trajectory_entry import HOTPOT_QUESTIONS_SCHEMA as SCHEMA, run_entry

if __name__ == "__main__":
    from search_comp.experiments.hotpotqa_deepseek import prepare_questions
    run_entry(__file__, SCHEMA, prepare_questions)
