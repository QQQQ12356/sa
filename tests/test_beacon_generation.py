"""Cross-turn Beacon reuse preserves compression boundaries and hybrid state."""
import os
from unittest.mock import patch

import pytest
import torch

from search_comp.evaluation.beacon_generation import BeaconGenerationState
from search_comp.evaluation.tool_agent import ModelGenerator
from test_beacon_qwen35_linear_memory import _tiny_model
from test_qwen3_whole_information import tiny_qwen3


@pytest.mark.parametrize('sample', [False, True])
def test_device_history_matches_stepwise_decode(sample):
    from search_comp.evaluation.presence_penalty import apply_presence_penalty
    from search_comp.models.beacon_common import apply_visible_repetition_penalty

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(7)
        model = _tiny_model('intersect').eval()
        ids = torch.tensor([[10, 11, 20, 21, 22, 23, 30]])
        regions = [(2, 6)]
        memory, logits = model.prefill_and_get_cache(ids, regions, return_last_logits=True)
        expected = []
        torch.manual_seed(11)
        for _ in range(16):
            scores = apply_visible_repetition_penalty(logits, memory._visible_token_ids, 1.1)
            scores = apply_presence_penalty(scores, expected, 1.5)
            token = (torch.multinomial(scores.softmax(-1), 1) if sample
                     else scores.argmax(-1, keepdim=True))
            expected.append(token.item())
            logits = model.decode_step(token)
        visible = memory._visible_token_ids.copy()
        torch.manual_seed(11)
        actual = model.beacon_generate(ids, regions=regions, max_new_tokens=16,
                                       do_sample=sample, eos_token_ids=[],
                                       repetition_penalty=1.1, presence_penalty=1.5)
        assert actual.tolist() == [expected]
        assert model._mem._visible_token_ids == visible


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def test_cache_requires_tokens_and_compression_layout_to_match():
    state = BeaconGenerationState()
    checkpoint = ([10, 20, 21], [(1, 3)], object())
    for encoded in (
        dict(input_ids=[10, 20, 22, 30], regions=[(1, 3)]),
        dict(input_ids=[10, 20, 21, 30], regions=[]),
        dict(input_ids=[10, 20, 21, 30], regions=[(1, 4)]),
        dict(input_ids=[10, 20, 21, 30], regions=[(0, 3)]),
        dict(input_ids=[10, 20, 21], regions=[(1, 3)]),
    ):
        state.checkpoints = [checkpoint]
        assert state.prepare(encoded) == encoded
        assert state.cached_input_tokens == 0
    state.checkpoints = [checkpoint]
    assert state.prepare(dict(input_ids=[10, 20, 21, 30, 40, 41],
                              regions=[(1, 3), (4, 6)])) == dict(input_ids=[30, 40, 41], regions=[(1, 3)])
    assert state.memory is checkpoint[2]
    assert state.cached_input_tokens == 3


@pytest.mark.parametrize('architecture', ['qwen3', 'qwen35'])
@pytest.mark.parametrize('position', ['append', 'intersect'])
@pytest.mark.parametrize('mode', ['window', 'whole'])
@torch.no_grad()
def test_multiturn_reuses_old_documents_and_matches_full_recompute(architecture, position, mode):
    torch.manual_seed(7)
    model = tiny_qwen3() if architecture == 'qwen3' else _tiny_model(position)
    model.beacon_config.beacon_pos = position
    model.beacon_config.beacon_information_mode = mode
    cached = ModelGenerator(model, Tokenizer(), beacon=True, repetition_penalty=1.1, presence_penalty=1.5)
    full = ModelGenerator(model, Tokenizer(), beacon=True, repetition_penalty=1.1, reuse_beacon_cache=False, presence_penalty=1.5)
    cached.start_question('Q')
    prompt = dict(input_ids=[10, 11, 20, 21, 22, 23, 30, 31], regions=[(2, 6)])
    # Treat assistant output as reserialized: this exercises the stable tool
    # checkpoint rather than requiring generated text to round-trip exactly.
    for turn in range(3):
        compressed = []
        native_forward = model._native_forward

        def record(*args, **kwargs):
            if model._mem._store == 'beacon':
                compressed.append(args[0].shape[1])
            return native_forward(*args, **kwargs)

        with patch.object(model, '_native_forward', side_effect=record):
            actual = cached(prompt, 3, stop_texts=[])
        actual_memory = model._mem.fork()
        if turn:
            assert cached.cached_input_tokens == previous_end
            assert len(compressed) == 1  # only the newly appended document
        assert actual == full(prompt, 3, stop_texts=[])
        expected_memory = model.prefill_and_get_cache(
            torch.tensor([prompt['input_ids'] + Tokenizer().encode(actual[0])[:-1]]), prompt['regions'])
        for actual_kv, expected_kv in zip(actual_memory._cache, expected_memory._cache):
            for actual_tensor, expected_tensor in zip(actual_kv, expected_kv):
                if actual_tensor is not None:
                    torch.testing.assert_close(actual_tensor, expected_tensor, atol=2e-5, rtol=2e-4)
        for name in ('_linear_recurrent', '_linear_conv'):
            for layer, value in getattr(actual_memory, name, {}).items():
                torch.testing.assert_close(value, getattr(expected_memory, name)[layer], atol=2e-5, rtol=2e-4)
        previous_end = prompt['regions'][-1][1]
        start = len(prompt['input_ids']) + 2
        prompt = dict(input_ids=prompt['input_ids'] + [40, 41, 50, 51, 52, 53, 60, 61],
                      regions=prompt['regions'] + [(start, start + 4)])
    cached.start_question('another question')
    assert cached(prompt, 2, stop_texts=[]) == full(prompt, 2, stop_texts=[])
    assert cached.cached_input_tokens == 0


@torch.no_grad()
def test_exact_generated_prefix_and_history_rewrite():
    model = _tiny_model()
    generator = ModelGenerator(model, Tokenizer(), beacon=True)
    full = ModelGenerator(model, Tokenizer(), beacon=True, reuse_beacon_cache=False)
    first = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    text, _, _ = generator(first, 3, stop_texts=[])
    second = dict(input_ids=first['input_ids'] + Tokenizer().encode(text) + [40, 41], regions=first['regions'])
    assert generator(second, 2, stop_texts=[]) == full(second, 2, stop_texts=[])
    assert generator.cached_input_tokens == len(first['input_ids']) + len(text) - 1
    second['input_ids'][2] = 24
    assert generator(second, 2, stop_texts=[]) == full(second, 2, stop_texts=[])
    assert generator.cached_input_tokens == 0
    generator.invalidate_history()
    assert not generator.beacon_state.checkpoints


@pytest.mark.parametrize('preserve_native', [False, True])
@torch.no_grad()
def test_sdpa_sampling_and_native_linear_state_match_full_recompute(preserve_native):
    model = _tiny_model('intersect')
    model.beacon_config.beacon_preserve_native_linear_state = preserve_native
    model.set_beacon_config(model.beacon_config)
    model.config.beacon_attention_backend = 'sdpa'
    cached = ModelGenerator(model, Tokenizer(), beacon=True, decoding='sample', top_p=0.9)
    full = ModelGenerator(model, Tokenizer(), beacon=True, decoding='sample', top_p=0.9, reuse_beacon_cache=False)
    first = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    cached(first, 2, stop_texts=[])
    second = dict(input_ids=first['input_ids'] + [40, 41, 50, 51, 52, 53, 60], regions=[(2, 6), (9, 13)])
    torch.manual_seed(42)
    actual = cached(second, 3, stop_texts=[])
    torch.manual_seed(42)
    assert actual == full(second, 3, stop_texts=[])
    assert cached.cached_input_tokens == 6
    stable = cached.beacon_state.checkpoints[0][2]
    generated = cached.beacon_state.checkpoints[1][2]
    assert stable._cache[1][0].untyped_storage().data_ptr() == generated._cache[1][0].untyped_storage().data_ptr()


@torch.no_grad()
def test_checkpoint_shares_full_attention_but_isolates_linear_state():
    model = _tiny_model()
    memory = model.prefill_and_get_cache(torch.tensor([[10, 11, 20, 21, 22, 23, 30]]), [(2, 6)])
    snapshot = memory.fork()
    assert snapshot._cache[1][0] is memory._cache[1][0]
    assert snapshot._linear_recurrent[0].data_ptr() != memory._linear_recurrent[0].data_ptr()
    assert snapshot._linear_conv[0].data_ptr() != memory._linear_conv[0].data_ptr()
    memory._linear_recurrent[0].zero_()
    memory._linear_conv[0].zero_()
    assert snapshot._linear_recurrent[0].abs().sum() > 0
    assert snapshot._linear_conv[0].abs().sum() > 0


@torch.no_grad()
def test_failed_generation_discards_partial_checkpoints():
    model = _tiny_model()
    model.config.eos_token_id = None
    generator = ModelGenerator(model, Tokenizer(), beacon=True)
    prompt = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    with patch.object(model, 'decode_step', side_effect=RuntimeError('interrupted')):
        with pytest.raises(RuntimeError, match='interrupted'):
            generator(prompt, 3, stop_texts=[])
    assert not generator.beacon_state.checkpoints
    generator(prompt, 1, stop_texts=[])
    assert generator.cached_input_tokens == 0


@pytest.mark.parametrize('architecture', ['qwen3', 'qwen35'])
@torch.no_grad()
def test_lora_wrapper_reuses_base_model_memory(architecture):
    peft = pytest.importorskip('peft')
    base = tiny_qwen3() if architecture == 'qwen3' else _tiny_model()
    model = peft.get_peft_model(base, peft.LoraConfig(
        task_type='CAUSAL_LM', r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
    )).eval()
    for name, parameter in model.named_parameters():
        if 'lora_B' in name:
            parameter.fill_(0.01)
    cached = ModelGenerator(model, Tokenizer(), beacon=True)
    full = ModelGenerator(model, Tokenizer(), beacon=True, reuse_beacon_cache=False)
    first = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    cached(first, 2, stop_texts=[])
    second = dict(input_ids=first['input_ids'] + [40, 41, 50, 51, 52, 53, 60], regions=[(2, 6), (9, 13)])
    assert cached(second, 2, stop_texts=[]) == full(second, 2, stop_texts=[])
    assert cached.cached_input_tokens == 6


@torch.no_grad()
def test_stop_does_not_forward_terminal_token_and_rope_tables_are_amortized():
    model = _tiny_model()
    ids = torch.tensor([[10, 11, 20, 21, 22, 23, 30]])

    def generate(**options):
        state = BeaconGenerationState()
        state.prepare(dict(input_ids=ids[0].tolist(), regions=[(2, 6)]))
        return model.beacon_generate(ids, regions=[(2, 6)], generation_state=state, **options)

    with patch.object(model, 'decode_step', wraps=model.decode_step) as decode:
        first = generate(max_new_tokens=1)
    assert decode.call_count == 0
    with patch.object(model, 'decode_step', wraps=model.decode_step) as decode:
        stopped = generate(max_new_tokens=5, eos_token_ids=first[0].tolist())
    assert torch.equal(first, stopped)
    assert decode.call_count == 0
    with patch.object(model, '_rope_for', wraps=model._rope_for) as rope:
        generate(max_new_tokens=12, eos_token_ids=[])
    assert rope.call_count < 8  # geometric growth, rather than once per token


@torch.no_grad()
def test_question_memory_is_preserved_across_turns():
    model = _tiny_model(question_memory_v1=True)
    cached = ModelGenerator(model, Tokenizer(), beacon=True)
    full = ModelGenerator(model, Tokenizer(), beacon=True, reuse_beacon_cache=False)
    cached.start_question('Q')
    full.start_question('Q')
    first = dict(input_ids=[10, 11, 20, 21, 22, 23, 30], regions=[(2, 6)])
    cached(first, 2, stop_texts=[])
    second = dict(input_ids=first['input_ids'] + [40, 41, 50, 51, 52, 53, 60], regions=[(2, 6), (9, 13)])
    assert cached(second, 2, stop_texts=[]) == full(second, 2, stop_texts=[])
    assert cached.cached_input_tokens == 6


def test_real_native_template_reuses_tool_boundary_after_reserialization():
    from transformers import AutoTokenizer
    from search_comp.evaluation.qwen_native_browser import encode_prompt, parse_assistant

    path = os.environ.get('TEST_TOKENIZER_PATH', 'artifacts/test-tokenizers/qwen35-baseline')
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    state = BeaconGenerationState()
    messages = [dict(role='system', content='Find evidence.'), dict(role='user', content='Which bridge?')]

    class Memory:
        def fork(self):
            return self

    for turn in range(1, 4):
        reply = '<think> Search again. </think><tool_call>{"name":"browser.search","arguments":{"query":"bridge"}}</tool_call>'
        messages.append(parse_assistant(reply, turn))
        messages.append(dict(role='tool', content=f' Evidence {turn}: red bridge. '))
        encoded = encode_prompt(tokenizer, messages, beacon=True)
        suffix = state.prepare(encoded)
        if turn > 1:
            assert state.cached_input_tokens == previous_end
            assert len(suffix['regions']) == 1
            assert len(suffix['input_ids']) < len(encoded['input_ids'])
        previous_end = encoded['regions'][-1][1]
        local_end = suffix['regions'][-1][1]
        state.save_prompt(Memory(), local_end)

@pytest.mark.parametrize("factory", [tiny_qwen3, _tiny_model])
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.inference_mode()
def test_incremental_decode_matches_full_rotation_and_isolates_forks(factory, backend):
    model = factory().eval()
    model.config.beacon_attention_backend = backend
    prompt = torch.tensor([[10, 11, 20, 21, 22, 23, 30]])
    memory = model.prefill_and_get_cache(prompt, [(2, 6)])
    tokens = torch.arange(10, 77).reshape(-1, 1, 1)
    model.beacon_incremental_decode = False
    reference = memory.fork()
    model._mem = reference
    expected = [model.decode_step(token) for token in tokens]
    assert not reference._decode_buffers

    model.beacon_incremental_decode = True
    model._mem = memory
    layer = memory.layer_types.index("full_attention")
    for i, token in enumerate(tokens):
        torch.testing.assert_close(model.decode_step(token), expected[i], rtol=0, atol=0)
        buffer = memory._decode_buffers[layer]
        if i == 0:
            original = buffer.key, buffer.value, buffer.rotated
            checkpoint = memory.fork()
        elif i == 1:
            assert all(old is new for old, new in zip(original, (buffer.key, buffer.value, buffer.rotated)))
        elif i == 64:
            assert buffer.key is not original[0]
    for actual, baseline in zip(memory._cache[layer], reference._cache[layer]):
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    # A divergent branch must never overwrite the original continuation.
    snapshot = [tensor.clone() for tensor in original]
    model._mem = checkpoint
    model.decode_step(torch.tensor([[99]]))
    for old, saved in zip(original, snapshot):
        torch.testing.assert_close(old, saved, rtol=0, atol=0, equal_nan=True)
    model.prefill_and_get_cache(prompt, [(2, 6)], reuse_cache=True)
    assert not checkpoint._decode_buffers
