"""Baseline protocol routes keep base weights and read capabilities isolated."""
from pathlib import Path
import json
from unittest.mock import patch

import pytest

from search_comp.experiments import offline_entry
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.experiments.benchmarks import resolve_target

ROOT = Path(__file__).resolve().parents[1]
MODES = [('46_run_browsecomp_plus', 'qwen-native', True),
         ('48_run_browsecomp_plus_official', 'official', False),
         ('49_run_browsecomp_plus_original', 'original', False),
         ('50_run_browsecomp_plus_official_read', 'official', True),
         ('51_run_browsecomp_plus_original_read', 'original', True)]


def settings(stem):
    return launcher_defaults(ROOT / 'scripts/baseline/sh' / (stem + '.sh'),
                             offline_entry.launcher_schema('baseline'))


@pytest.mark.parametrize('stem,profile,reading', MODES)
def test_baseline_launch_routes_base_model_without_training(stem, profile, reading):
    cfg = settings(stem)
    assert cfg['GENERATION']['prompt_profile'] == profile
    assert cfg['GENERATION']['allow_visit'] is reading
    assert 'TRAINING_RUN' not in cfg and 'CHECKPOINT' not in cfg
    assert cfg['GENERATION']['num_workers'] == 1
    with patch.object(offline_entry, 'load_settings', return_value=cfg), \
         patch('search_comp.experiments.benchmarks.run_offline_benchmark') as run:
        offline_entry.launch('baseline', stem + '.py', {})
    assert run.call_args.kwargs['method'] == 'baseline'
    assert run.call_args.kwargs['generation']['prompt_profile'] == profile
    assert resolve_target('baseline', None, cfg['MODEL_PATH'])[-1] == 'base-qwen35'


@pytest.mark.parametrize('stem,profile,reading', MODES[1:])
def test_only_official_allows_switching_read_capability(stem, profile, reading):
    cfg = settings(stem)
    cfg['GENERATION']['allow_visit'] = not reading
    with patch.object(offline_entry, 'load_settings', return_value=cfg), \
         patch('search_comp.experiments.benchmarks.run_offline_benchmark') as run:
        if profile == 'official':
            offline_entry.launch('baseline', stem + '.py', {})
            assert run.call_args.kwargs['generation']['allow_visit'] is not reading
        else:
            with pytest.raises(ValueError, match='对应入口'):
                offline_entry.launch('baseline', stem + '.py', {})


def test_scoring_rejects_another_read_mode(tmp_path):
    cfg = settings('50_run_browsecomp_plus_official_read')
    cfg['EVALUATION_DIR'] = str(tmp_path)
    (tmp_path / 'evaluation.json').write_text(json.dumps(
        {'generation': {'prompt_profile': 'official', 'allow_visit': False}}))
    with patch.object(offline_entry, 'load_settings', return_value=cfg), \
         pytest.raises(ValueError, match='读取能力'):
        offline_entry.launch('baseline', '50_run_browsecomp_plus_official_read.py', {})


def test_baseline_cannot_borrow_training_identity():
    with pytest.raises(ValueError, match='不接受训练实验'):
        resolve_target('baseline', '/another/method/run', '/base/model')


@pytest.mark.parametrize('reading', [False, True])
@pytest.mark.parametrize('prompt_data', [None, ''])
@pytest.mark.parametrize('vllm_urls', [None, 'http://127.0.0.1:8010/v1'])
def test_base_official_passes_workflow_validation(tmp_path, capsys, reading, prompt_data, vllm_urls):
    from search_comp.experiments.benchmarks import offline_options
    from search_comp.workflows.offline_benchmark import run

    args = offline_options('browsecomp-plus', tmp_path, prompt_profile='official',
        model_origin='base-qwen35', kind='plain', allow_visit=reading,
        snippet_tokenizer_path=tmp_path, dry_run=True, prompt_data=prompt_data,
        vllm_urls=vllm_urls, vllm_concurrency=1, vllm_timeout=300)
    run(args)
    assert json.loads(capsys.readouterr().out)['model_origin'] == 'base-qwen35'


@pytest.mark.parametrize('reading', [False, True])
def test_base_official_rejects_prompt_override(tmp_path, reading):
    from search_comp.experiments.benchmarks import offline_options
    from search_comp.workflows.offline_benchmark import run

    args = offline_options('browsecomp-plus', tmp_path, prompt_profile='official',
        model_origin='base-qwen35', kind='plain', allow_visit=reading,
        snippet_tokenizer_path=tmp_path, prompt_data=tmp_path / 'prompt.jsonl', dry_run=True)
    with pytest.raises(ValueError, match='official task profile does not accept PROMPT_DATA'):
        run(args)


@pytest.mark.parametrize('reading', [False, True])
def test_original_prompt_cannot_borrow_the_other_capability(tmp_path, monkeypatch, reading):
    from search_comp.experiments import benchmarks
    from search_comp.data import agent_prompt

    source = tmp_path / 'prompt.jsonl'
    wrong = 'original' if reading else 'original-read'
    source.write_text(json.dumps({'system_prompt_mode': wrong}) + '\n')
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    monkeypatch.setattr(agent_prompt, 'resolve_original_system_prompt',
                        lambda _: ('system', str(source)))
    with pytest.raises(ValueError, match='must match ALLOW_VISIT'):
        benchmarks.evaluate(method='baseline', benchmark='browsecomp-plus',
            benchmark_dir=tmp_path, training_run=None, model_path=tmp_path,
            prompt_data=source, run_name='test', environment={},
            generation={'prompt_profile': 'original', 'allow_visit': reading})
