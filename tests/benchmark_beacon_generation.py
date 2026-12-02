"""Local CPU microbenchmark; no model downloads or external benchmark data."""
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import torch
import transformers
from search_comp.evaluation.tool_agent import ModelGenerator
from test_beacon_generation import Tokenizer
from test_beacon_qwen35_linear_memory import _tiny_model


def make_prompts():
    prompts = []
    ids, regions = list(range(10, 26)), []
    for _ in range(12):
        start = len(ids)
        ids = ids + [20 + i % 80 for i in range(256)] + [30, 31, 32, 33]
        regions = regions + [(start, start + 256)]
        prompts.append(dict(input_ids=ids, regions=regions))
    return prompts


@torch.inference_mode()
def run(model, prompts, reuse):
    generator = ModelGenerator(model, Tokenizer(), beacon=True, reuse_beacon_cache=reuse)
    generator.start_question('Q')
    counts = dict(forward_tokens=0, compressed_windows=0, reused_tokens=0)
    original = model._native_forward

    def forward(*args, **kwargs):
        counts['forward_tokens'] += args[0].shape[1]
        counts['compressed_windows'] += model._mem._store == 'beacon'
        return original(*args, **kwargs)

    outputs = []
    began = time.perf_counter()
    with patch.object(model, '_native_forward', side_effect=forward):
        for prompt in prompts:
            outputs.append(generator(prompt, 4, stop_texts=[]))
            counts['reused_tokens'] += generator.cached_input_tokens or 0
    return time.perf_counter() - began, counts, outputs

def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = _tiny_model('intersect')
    model.beacon_config.beacon_information_mode = 'whole'
    model.beacon_config.beacon_ratio = 16
    model.beacon_config.beacon_keep_window = 0
    prompts = make_prompts()
    for reuse in (False, True):
        run(model, prompts, reuse)
    samples, counts, outputs = {'full': [], 'incremental': []}, {}, {}
    for repeat in range(5):
        for reuse in ((False, True) if repeat % 2 == 0 else (True, False)):
            key = 'incremental' if reuse else 'full'
            elapsed, counts[key], outputs[key] = run(model, prompts, reuse)
            samples[key].append(elapsed)
        assert outputs['incremental'] == outputs['full']
    full_median = statistics.median(samples['full'])
    incremental_median = statistics.median(samples['incremental'])
    report = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                  device='cpu', threads=1, architecture='tiny Qwen3.5: linear_attention + full_attention',
                  hidden_size=32, turns=12, document_tokens_per_turn=256, max_new_tokens=4,
                  layout='intersect/whole', ratio=16, repetitions=5,
                  full_seconds=samples['full'], incremental_seconds=samples['incremental'],
                  full_median_seconds=full_median, incremental_median_seconds=incremental_median,
                  speedup=full_median / incremental_median,
                  full_counts=counts['full'], incremental_counts=counts['incremental'],
                  generated_outputs_match=True)
    output = ROOT / 'artifacts' / 'beacon_incremental_benchmark.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
