"""NQ judge regressions with no network or model weights."""
import json
from unittest.mock import Mock

import pytest

from search_comp.experiments.benchmarks import offline_options
from search_comp.experiments.qa_trajectories import score_answers
from search_comp.workflows import offline_benchmark as workflow


def test_nq_judges_extracted_answer_with_aliases_and_full_denominator(tmp_path):
    rows = [dict(id=str(i), query='Which country?', answer='United States', answer_aliases=['USA'])
            for i in range(5)]
    predictions = {
        '0': dict(status='completed', final_response='Explanation: text\nExact Answer: America\nConfidence: 95%'),
        '1': dict(status='completed', final_response='Answer: Canada'),
        '2': dict(status='failed', final_response='USA'),
        '3': dict(status='completed', final_response='Answer: '),
    }
    judge = Mock(side_effect=['A', 'B', 'A', 'B'])
    summary = score_answers(rows, predictions, tmp_path, nq_judge=judge)
    assert summary['llm_judge_accuracy'] == 0.2
    assert summary['em'] == summary['f1'] == 0
    assert summary['complete'] and judge.call_count == 4
    assert json.loads((tmp_path / 'judge_preflight.json').read_text())['passed']
    fields = json.loads(judge.call_args_list[2].args[0].split('\n', 1)[1])
    assert fields['reference_answer'] == ['United States', 'USA']
    assert fields['candidate_answer'] == 'America'
    details = json.loads((tmp_path / 'per_question.json').read_text())
    assert [row['judge_score'] for row in details] == [1, 0, 0, 0, 0]
    assert len((tmp_path / 'judge.jsonl').read_text().splitlines()) == 5


@pytest.mark.parametrize('backend', ['local', 'openai'])
def test_nq_score_backend_and_invalid_label(tmp_path, monkeypatch, backend):
    monkeypatch.setenv('OPENAI_API_KEY', 'fixture')
    factory = Mock(return_value=Mock(return_value='unknown'))
    if backend == 'local':
        monkeypatch.setattr(workflow, 'LocalJudge', factory)
    else:
        monkeypatch.setattr('search_comp.evaluation.judging.ChatJudge', factory)
    args = offline_options('nq', tmp_path, action='score', llm_judge=True, judge_backend=backend,
                           judge_model=tmp_path if backend == 'local' else 'fixture',
                           judge_url='https://example.org/v1', judge_timeout=30,
                           judge_attempts=1, skip_judge_preflight=True)
    predictions = tmp_path / 'predictions.jsonl'
    predictions.write_text(json.dumps(dict(id='q', status='completed', final_response='Paris')) + '\n')
    rows = [dict(id='q', query='Which city?', answer='Paris')]
    manifest = dict(questions_sha256='x', corpus_sha256='y', questions=1,
                    canonical_corpus=True, corpus_scope='test')
    with pytest.raises(RuntimeError, match='judge errors'):
        workflow.score_phase(args, tmp_path, rows, manifest, predictions)
    summary = json.loads((tmp_path / 'summary.metrics.json').read_text())
    assert summary['em'] == summary['f1'] == 1
    assert summary['judge_errors'] == 1 and not summary['complete']
    assert summary['judge_backend'] == backend
    assert json.loads((tmp_path / 'judge.jsonl').read_text())['score'] is None
    factory.assert_called_once()
