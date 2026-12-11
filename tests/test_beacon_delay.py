"""Delay exposes raw observations once without committing raw reader states."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from search_comp.evaluation.beacon_generation import BeaconGenerationState
from search_comp.evaluation.tool_agent import ModelGenerator, decoding_options
from test_beacon_generation import Tokenizer
from test_beacon_qwen35_linear_memory import _tiny_model
from test_qwen3_whole_information import tiny_qwen3


def assert_memory_equal(actual, expected):
    for actual_layer, expected_layer in zip(actual._cache, expected._cache):
        for left, right in zip(actual_layer, expected_layer):
            if left is not None:
                torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-4)
    for name in ('_linear_recurrent', '_linear_conv'):
        left, right = getattr(actual, name, {}), getattr(expected, name, {})
        assert left.keys() == right.keys()
        for layer in left:
            torch.testing.assert_close(left[layer], right[layer], atol=2e-5, rtol=2e-4)
    assert actual._visible_token_ids == expected._visible_token_ids


@pytest.mark.parametrize('architecture', ['qwen3', 'qwen35-append', 'qwen35-intersect'])
@pytest.mark.parametrize('sampling', [False, True])
@torch.no_grad()
def test_raw_completion_then_strict_compressed_replay(architecture, sampling):
    torch.manual_seed(7)
    model = tiny_qwen3() if architecture == 'qwen3' else _tiny_model(architecture.split('-')[1])
    ids = torch.tensor([[10, 11, 20, 21, 22, 23, 30]])
    regions = [(2, 6)]
    options = dict(max_new_tokens=3, eos_token_ids=[], do_sample=sampling,
                   temperature=0.8, top_p=0.9)
    raw_state = BeaconGenerationState()
    raw_state.prepare(dict(input_ids=ids[0].tolist(), regions=[]))
    torch.manual_seed(42)
    raw = model.beacon_generate(ids, regions=[], generation_state=raw_state, **options)
    raw_memory = model._mem
    state = BeaconGenerationState()
    state.prepare(dict(input_ids=ids[0].tolist(), regions=regions))
    torch.manual_seed(42)
    actual = model.beacon_generate(ids, regions=regions, generation_state=state,
                                   beacon_mode='delay', **options)
    assert torch.equal(actual, raw)
    committed = model._mem
    expected_ids = torch.cat([ids, actual[:, :-1]], dim=1)
    expected = model.prefill_and_get_cache(expected_ids, regions)
    assert_memory_equal(committed, expected)
    assert committed._cache[-1][0].shape[2] < raw_memory._cache[-1][0].shape[2]
    assert state.checkpoints[-1][0] == expected_ids[0].tolist()
    assert state.checkpoints[-1][1] == regions


@torch.no_grad()
def test_delay_multiple_turns_rewrite_and_question_reset():
    model = _tiny_model()
    generator = ModelGenerator(model, Tokenizer(), beacon=True, beacon_mode='delay')
    prompt = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    for turn in range(3):
        with patch.object(model, '_beacon_generate_loop', wraps=model._beacon_generate_loop) as loop:
            text, _, _ = generator(prompt, 3, stop_texts=[])
        # Existing observations are cached; the new batch alone stays raw.
        assert loop.call_args.args[1] == []
        actual = model._mem
        ids = torch.tensor([prompt['input_ids'] + Tokenizer().encode(text)[:-1]])
        expected = model.prefill_and_get_cache(ids, prompt['regions'])
        assert_memory_equal(actual, expected)
        start = len(prompt['input_ids']) + 2
        # Rewritten assistant serialization forces the stable prompt checkpoint.
        prompt = dict(input_ids=prompt['input_ids'] + [40, 41, 50, 51, 52, 53, 60],
                      regions=prompt['regions'] + [(start, start + 4)])
    # A suffix rewrite after old observations forces full recompute, but does
    # not give old unchanged observations another raw-reading opportunity.
    generator.beacon_state.checkpoints = []
    with patch.object(model, '_beacon_generate_loop', wraps=model._beacon_generate_loop) as loop:
        generator(prompt, 1, stop_texts=[])
    assert loop.call_args.args[1] == prompt['regions'][:-1]
    generator.start_question('new question')
    assert not generator.beacon_state.delay_regions
    assert not generator.beacon_state.checkpoints


@torch.no_grad()
@pytest.mark.parametrize('failed_prefill', [1, 2, 3])
def test_delay_failure_discards_partial_state(failed_prefill):
    model = _tiny_model()
    generator = ModelGenerator(model, Tokenizer(), beacon=True, beacon_mode='delay')
    prompt = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    prefill = model.prefill_and_get_cache
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failed_prefill:
            raise RuntimeError('interrupted')
        return prefill(*args, **kwargs)

    with patch.object(model, 'prefill_and_get_cache', side_effect=interrupt):
        with pytest.raises(RuntimeError, match='interrupted'):
            generator(prompt, 3, stop_texts=[])
    assert not generator.beacon_state.checkpoints
    assert generator.beacon_state.memory is None
    generator(prompt, 1, stop_texts=[])
    assert generator.cached_input_tokens == 0


@torch.no_grad()
def test_no_new_observation_does_not_reopen_raw_branch():
    model = _tiny_model()
    generator = ModelGenerator(model, Tokenizer(), beacon=True, beacon_mode='delay')
    prompt = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    text, _, _ = generator(prompt, 1, stop_texts=[])
    prompt['input_ids'] += Tokenizer().encode(text) + [40]
    with patch('search_comp.models.beacon_delay.generate_delayed') as delayed:
        generator(prompt, 1, stop_texts=[])
    delayed.assert_not_called()


def test_all_beacon_launchers_expose_mode():
    import runpy
    from pathlib import Path
    from search_comp.experiments.shell_config import launcher_defaults

    for filename in Path('scripts/beacon/py').glob('*.py'):
        schema = runpy.run_path(str(filename)).get('SCHEMA', {})
        if 'GENERATION__DECODING' in schema:
            settings = launcher_defaults(filename.parent.parent / 'sh' / (filename.stem + '.sh'), schema)
            assert settings['GENERATION']['beacon_mode'] == 'immediate'


def test_delay_configuration_rejects_unsupported_paths():
    model = _tiny_model()
    for options in (dict(beacon=False), dict(beacon=True, reuse_beacon_cache=False)):
        with pytest.raises(ValueError, match='delay requires'):
            ModelGenerator(model, Tokenizer(), beacon_mode='delay', **options)
    model.beacon_config.beacon_preserve_native_linear_state = True
    with pytest.raises(ValueError, match='preserve_native'):
        ModelGenerator(model, Tokenizer(), beacon=True, beacon_mode='delay')
    with pytest.raises(ValueError, match='only supported'):
        decoding_options(SimpleNamespace(beacon_mode='delay', kind='plain'))
    assert decoding_options(SimpleNamespace(beacon_mode='delay', kind='beacon')) == {'beacon_mode': 'delay'}
    assert decoding_options(SimpleNamespace(beacon_mode='delay', kind=None)) == {'beacon_mode': 'delay'}
