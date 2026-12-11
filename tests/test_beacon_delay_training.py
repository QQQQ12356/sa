"""Delay training counts raw CE once and keeps differentiable strict memory."""

import copy
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from search_comp.models.beacon_config import BeaconConfig
from search_comp.models import beacon_delay
from search_comp.models.beacon_delay import delayed_training_groups
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.trainer.beacon_distillation_trainer import select_distillation_positions
from test_beacon_delay import assert_memory_equal
from test_beacon_qwen35_linear_memory import _tiny_model
from test_qwen3_whole_information import tiny_qwen3


def batch():
    ids = torch.tensor([[10, 11, 20, 21, 22, 23, 30, 31, 32, 33,
                         40, 41, 42, 43, 50, 51, 52]])
    labels = ids.clone()
    labels[:, :6] = -100
    labels[:, 10:14] = -100
    return dict(input_ids=ids, labels=labels, regions=[(2, 6), (10, 14)])


def model_for(architecture='qwen35', position='append', checkpoint=False):
    torch.manual_seed(7)
    model = tiny_qwen3() if architecture == 'qwen3' else _tiny_model(position)
    config = BeaconConfig.from_dict({**model.beacon_config.to_dict(),
                                    'beacon_train_mode': 'delay',
                                    'beacon_checkpoint_blocks': checkpoint,
                                    'beacon_checkpoint_loss': checkpoint,
                                    'beacon_readout_distill_weight': 0,
                                    'beacon_continuation_loss_weight': 0})
    model.set_beacon_config(config)
    return model.train()


@pytest.mark.parametrize('architecture', ['qwen3', 'qwen35'])
@pytest.mark.parametrize('position', ['append', 'intersect'])
def test_delay_ce_matches_independent_raw_turns_and_commits_strict_state(architecture, position):
    model = model_for(architecture, position)
    reference = copy.deepcopy(model)
    reference.beacon_config.beacon_train_mode = 'immediate'
    inputs = batch()
    result = model(**inputs)
    committed = model._mem
    assert committed._valid_num.sum() == (inputs['labels'][:, 1:] != -100).sum()

    # Independent full-history forwards: turn one sees D1 raw; turn two sees
    # D1 compressed and D2 raw. Each target is included exactly once.
    first = reference(input_ids=inputs['input_ids'][:, :10],
                      labels=inputs['labels'][:, :10], regions=[]).loss
    last_labels = inputs['labels'].clone()
    last_labels[:, :11] = -100
    second = reference(input_ids=inputs['input_ids'], labels=last_labels,
                       regions=inputs['regions'][:1]).loss
    expected = (first * 4 + second * 3) / 7
    torch.testing.assert_close(result.loss, expected, atol=2e-5, rtol=2e-4)
    result.loss.backward()
    expected.backward()
    for (name, parameter), (_, other) in zip(model.named_parameters(), reference.named_parameters()):
        if parameter.grad is not None and other.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=3e-5, rtol=3e-4, msg=name)
    writer_grads = [p.grad for n, p in model.named_parameters() if 'beacon_' in n and p.grad is not None]
    assert any(grad.abs().sum() > 0 for grad in writer_grads)

    with torch.no_grad():
        strict = reference.prefill_and_get_cache(inputs['input_ids'], inputs['regions'])
    # Training memory does not track visible IDs; prefill does.
    strict._visible_token_ids.clear()
    assert_memory_equal(committed, strict)


@pytest.mark.parametrize('checkpoint', [False, True])
def test_checkpoint_and_cpu_offload_preserve_gradients(checkpoint):
    model = model_for(checkpoint=checkpoint)
    baseline = copy.deepcopy(model)
    baseline.beacon_config.beacon_checkpoint_blocks = False
    baseline.beacon_config.beacon_checkpoint_loss = False
    model.beacon_config.beacon_cpu_offload_activations = True
    actual, expected = model(**batch()).loss, baseline(**batch()).loss
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    for (name, p), (_, other) in zip(model.named_parameters(), baseline.named_parameters()):
        if p.grad is not None:
            assert other.grad is not None, name
            torch.testing.assert_close(p.grad, other.grad, atol=3e-5, rtol=3e-4, msg=name)


def test_output_distillation_reads_compressed_replay_once():
    model = model_for()
    inputs = batch()
    model.beacon_config.beacon_output_distill_weight = 0.2
    positions = select_distillation_positions(inputs['labels'], inputs['regions'], strategy='all')
    targets = torch.randn(1, positions.numel(), model.config.vocab_size)
    with patch.object(model, '_output_distillation_loss', wraps=model._output_distillation_loss) as kd:
        result = model(**inputs, distill_positions=positions, teacher_logits=targets)
    assert sum(call.args[0].shape[1] for call in kd.call_args_list) == positions.numel()
    assert model._last_loss_parts['kd_loss'] > 0
    result.loss.backward()
    assert model.model.beacon_embed_tokens.weight.grad.abs().sum() > 0


def test_tool_batch_grouping_and_single_token_assistant():
    labels = torch.full((1, 12), -100)
    labels[:, 7] = 30  # shifted row 7 supervises the sole assistant token at 8
    assert delayed_training_groups([(2, 4), (5, 8), (9, 11)], labels, 12) == [(2, 9), (9, 12)]
    model = model_for()
    inputs = batch()
    inputs['labels'][:, 6:10] = -100
    reference = copy.deepcopy(model)
    reference.beacon_config.beacon_train_mode = 'immediate'
    torch.testing.assert_close(model(**inputs).loss,
                               reference(input_ids=inputs['input_ids'], labels=inputs['labels'], regions=[]).loss)


def test_configuration_and_training_launchers():
    for values in ({'beacon_train_mode': 'invalid'},
                   {'beacon_train_mode': 'delay', 'beacon_preserve_native_linear_state': True},
                   {'beacon_train_mode': 'delay', 'enable_beacon': False}):
        with pytest.raises(ValueError, match='delay|beacon_train_mode'):
            BeaconConfig(**values)
    model = model_for()
    assert BeaconConfig.from_model_config(model.config).beacon_train_mode == 'delay'
    for name in ('10_train_openseeker', '11_train_research'):
        filename = Path('scripts/beacon/py') / (name + '.py')
        schema = runpy.run_path(str(filename))['SCHEMA']
        settings = launcher_defaults(filename.parent.parent / 'sh' / (name + '.sh'), schema)
        assert settings['BEACON']['beacon_train_mode'] == 'immediate'


def test_trainer_output_distillation_backward(tmp_path):
    from test_beacon_output_distillation import _models

    model, teacher, trainer = _models(tmp_path)
    model.beacon_config.beacon_train_mode = 'delay'
    loss = trainer.compute_loss(model, batch())
    loss.backward()
    assert model._last_loss_parts['kd_loss'] > 0
    assert model.model.beacon_embed_tokens.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_lora_delay_backward_with_frozen_base():
    peft = pytest.importorskip('peft')
    model = peft.get_peft_model(model_for(checkpoint=True), peft.LoraConfig(
        task_type='CAUSAL_LM', r=2, lora_alpha=4, lora_dropout=0,
        target_modules=['q_proj', 'v_proj'],
    ))
    for name, parameter in model.named_parameters():
        if 'beacon' in name:
            parameter.requires_grad_(True)
    loss = model(**batch()).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if 'beacon' in name)
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in model.named_parameters() if 'lora_' in name)


def test_auxiliary_losses_are_only_collected_on_strict_branch():
    model = _tiny_model(question_memory_v1=True).train()
    model.beacon_config.beacon_train_mode = 'delay'
    model.beacon_config.beacon_continuation_loss_weight = 0.1
    model.beacon_config.beacon_continuation_tokens = 1
    reference = copy.deepcopy(model)
    reference.beacon_config.beacon_train_mode = 'immediate'
    ids = torch.arange(10, 32).unsqueeze(0)
    labels = ids.clone()
    labels[:, 2:10] = labels[:, 13:19] = -100
    inputs = dict(input_ids=ids, labels=labels, regions=[(2, 10), (13, 19)],
                  question_input_ids=ids[:, :2])
    result = model(**inputs)
    reference(**inputs)
    for name in ('cont_loss', 'readout_loss'):
        assert model._last_loss_parts[name] > 0
        torch.testing.assert_close(model._last_loss_parts[name], reference._last_loss_parts[name])
    result.loss.backward()


def test_random_ratio_is_sampled_once_and_validation_uses_delay():
    model = model_for()
    model.beacon_config.beacon_compression_mode = 'random'
    model.beacon_config.beacon_compression_ratios = [1, 2, 4]
    with patch.object(model.beacon_config, 'sample_compression_ratio', return_value=2) as sample:
        model(**batch()).loss.backward()
    sample.assert_called_once_with(training=True)
    model.eval()
    with torch.no_grad(), patch('search_comp.models.beacon_delay.forward_delayed',
                               wraps=beacon_delay.forward_delayed) as forward:
        model(**batch())
    forward.assert_called_once()
