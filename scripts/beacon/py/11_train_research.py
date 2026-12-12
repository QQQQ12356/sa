#!/usr/bin/env python3
"""执行适配器；参数只在同名 sh 文件中修改。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# 类型定义，无运行默认值；由同名 SH 传入。
from search_comp.experiments.training_entry import training_schema
SCHEMA = training_schema('beacon')

if __name__ == "__main__":
    from search_comp.experiments.shell_config import load_settings
    globals().update(load_settings(__file__, SCHEMA))
    from search_comp.experiments.training import train
    train(
        method="beacon", dataset_name=DATASET_NAME, dataset_dir=DATASET_DIR,
        model_path=MODEL_PATH, model_family=MODEL_FAMILY, training=TRAINING,
        distributed=DISTRIBUTED, run_name=RUN_NAME, plan_only=PLAN_ONLY,
        environment=ENVIRONMENT, beacon=BEACON,
    )
