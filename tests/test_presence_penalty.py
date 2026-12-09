"""Presence penalty has completion-only scope across all generation backends."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import httpx
import pytest
import torch

from search_comp.evaluation.presence_penalty import CompletionPresencePenalty
from search_comp.evaluation.tool_agent import ModelGenerator, decoding_options
from search_comp.evaluation.vllm_client import VllmClient, served_name
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.models.beacon_common import BeaconCausalLMMixin


def test_presence_is_additive_once_per_token_and_excludes_prompt():
    scores = torch.tensor([[0., 3., 2.5, -1.], [0., 3., 2.5, -1.]])
    ids = torch.tensor([[2, 2, 1, 1], [1, 1, 3, 3]])
    actual = CompletionPresencePenalty(2, 1.5)(ids, scores)
    torch.testing.assert_close(actual, torch.tensor([[0., 1.5, 2.5, -1.], [0., 3., 2.5, -2.5]]))
    torch.testing.assert_close(scores, torch.tensor([[0., 3., 2.5, -1.], [0., 3., 2.5, -1.]]))
    torch.testing.assert_close(CompletionPresencePenalty(2, 0)(ids, scores), scores)


@pytest.mark.parametrize('penalty', [-2.1, 2.1, float('nan'), float('inf')])
def test_presence_rejects_invalid_values(penalty):
    with pytest.raises(ValueError, match='presence-penalty'):
        decoding_options(SimpleNamespace(presence_penalty=penalty))


@pytest.mark.parametrize('penalty, expected', [(0, [[1, 1]]), (1.5, [[1, 2]])])
def test_beacon_presence_resets_each_completion_even_with_reused_cache(penalty, expected):
    class Fake:
        config = SimpleNamespace(eos_token_id=9)

        def prefill_and_get_cache(self, *args, **kwargs):
            # Historical/visible token 1 must not affect this completion.
            return SimpleNamespace(_visible_token_ids={1, 2}), self.logits()

        def logits(self):
            return torch.tensor([[0., 3., 2.5, 0., 0., 0., 0., 0., 0., 0.]])

        def decode_step(self, token):
            return self.logits()

    for _ in range(2):
        result = BeaconCausalLMMixin._beacon_generate_loop(
            Fake(), torch.tensor([[1, 2]]), [], 2, False, 1., 1., [9], None, None,
            reuse_cache=True, presence_penalty=penalty)
        assert result.tolist() == expected


def test_plain_generator_applies_presence_before_token_selection():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(to_dict=lambda: {}, eos_token_id=9, bos_token_id=0)

        def generate(self, input_ids, logits_processor, **kwargs):
            for _ in range(2):
                scores = torch.tensor([[0., 3., 2.5, 0.]])
                for processor in logits_processor:
                    scores = processor(input_ids, scores)
                input_ids = torch.cat([input_ids, scores.argmax(-1, keepdim=True)], dim=1)
            return input_ids

    generator = ModelGenerator(Model(), SimpleNamespace(pad_token_id=0, decode=lambda ids, **kw: str(ids)),
                               presence_penalty=1.5, reuse_plain_cache=False)
    for _ in range(2):
        text, _, _ = generator({'input_ids': [1, 2], 'regions': []}, 2)
        assert text == '[1, 2]'
    assert generator.metadata['presence_penalty'] == 1.5
    assert generator.metadata['presence_scope'] == 'current_completion'


def test_vllm_sends_presence_and_records_effective_value(tmp_path):
    def route(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'data': [dict(id=served_name('checkpoint'), root=str(tmp_path))]})
        assert json.loads(request.content)['presence_penalty'] == 1.5
        return httpx.Response(200, json=dict(choices=[dict(text='done', finish_reason='stop')],
                                             usage=dict(completion_tokens=1)))

    with httpx.Client(transport=httpx.MockTransport(route)) as http:
        client = VllmClient(http, 'http://127.0.0.1:8000/v1', str(tmp_path), 'checkpoint',
                            {'presence_penalty': 1.5}, 100)
        assert client({'input_ids': [1]}, 2)[0] == 'done'
        assert client.metadata['presence_penalty'] == 1.5


def test_every_generation_launcher_exposes_presence_penalty():
    root = Path(__file__).resolve().parents[1]
    checked = []
    for launcher in (root / 'scripts').rglob('*.sh'):
        if 'export SA_GENERATION__REPETITION_PENALTY=' not in launcher.read_text(encoding='utf-8'):
            continue
        adapter = launcher.parent.parent / 'py' / (launcher.stem + '.py')
        schema = runpy.run_path(str(adapter), run_name='inspect_parameters')['SCHEMA']
        settings = launcher_defaults(launcher, schema)
        assert settings['GENERATION']['presence_penalty'] == 1.5, launcher
        checked.append(launcher)
    assert len(checked) >= 18
