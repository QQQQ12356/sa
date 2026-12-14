"""Compare Beacon decode paths on identical CPU inputs, excluding prefill."""
from pathlib import Path
import statistics
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_beacon_qwen35_linear_memory import _tiny_model
from test_qwen3_whole_information import tiny_qwen3


@torch.inference_mode()
def benchmark(model):
    prompt = torch.arange(2048).remainder(100).view(1, -1)
    memory = model.prefill_and_get_cache(prompt, [(4, 8)])
    tokens = torch.randint(1, 100, (96, 1, 1)).unbind()
    samples = {False: [], True: []}
    for repeat in range(7):
        outputs = {}
        for enabled in ((False, True) if repeat % 2 else (True, False)):
            model._mem = memory.fork()
            model.beacon_incremental_decode = enabled
            start = time.perf_counter()
            outputs[enabled] = torch.cat([model.decode_step(token) for token in tokens])
            if repeat:
                samples[enabled].append(time.perf_counter() - start)
        torch.testing.assert_close(outputs[False], outputs[True], rtol=0, atol=0)
    baseline, incremental = (statistics.median(samples[flag]) for flag in (False, True))
    print(f'{type(model).__name__}: full={baseline:.4f}s incremental={incremental:.4f}s '
          f'speedup={baseline / incremental:.2f}x')


if __name__ == '__main__':
    torch.manual_seed(7)
    torch.set_num_threads(1)
    for model in (tiny_qwen3(), _tiny_model('intersect').eval()):
        benchmark(model)
