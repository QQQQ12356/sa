"""Judge diagnostics expose swallowed failures only when explicitly enabled."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from search_comp.evaluation.judging import attempt_judgment


@pytest.mark.parametrize('enabled', [False, True])
def test_judge_exception_diagnostics_are_opt_in(monkeypatch, capsys, enabled):
    monkeypatch.setenv('SA_DEBUG_JUDGE', '1' if enabled else '0')

    def fail():
        raise ValueError('judge generation exhausted token budget')

    result, history = attempt_judgment(fail, lambda raw: raw, attempts=2, delay=0)
    assert result is None
    assert len(history) == 2
    assert all(row['error'] == 'ValueError' and not row['valid'] for row in history)
    stderr = capsys.readouterr().err
    if enabled:
        assert 'Traceback' in stderr
        assert 'attempt 2/2 failed: ValueError' in stderr
        assert all(row['debug_message'] == 'judge generation exhausted token budget' for row in history)
    else:
        assert stderr == ''
        assert all('debug_message' not in row for row in history)


@pytest.mark.parametrize('stage', ['load', 'template'])
def test_local_judge_logs_last_stage_before_failure(tmp_path, monkeypatch, capsys, stage):
    from search_comp.offline.scoring import LocalJudge

    monkeypatch.setenv('SA_DEBUG_JUDGE', '1')
    tokenizer = Mock()
    tokenizer.apply_chat_template.side_effect = ValueError('template failed')
    model = Mock()
    model.eval.return_value = model
    loader = Mock(return_value=model)
    if stage == 'load':
        loader.side_effect = ValueError('model load failed')
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(bfloat16='bfloat16'))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader), set_seed=Mock()))

    prompt = 'private prompt'

    def call():
        return LocalJudge(tmp_path)(prompt)

    _, history = attempt_judgment(call, lambda raw: raw, attempts=1, delay=0)
    stderr = capsys.readouterr().err
    assert 'loading tokenizer:' in stderr
    assert 'tokenizer loaded; loading model:' in stderr
    assert 'private prompt' not in stderr
    if stage == 'load':
        assert '[judge] model loaded' not in stderr
        assert history[0]['debug_message'] == 'model load failed'
    else:
        assert '[judge] model loaded' in stderr
        assert 'applying chat template: enable_thinking=False' in stderr
        assert history[0]['debug_message'] == 'template failed'
