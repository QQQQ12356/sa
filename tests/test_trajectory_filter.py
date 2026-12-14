"""NQ preparation quality decisions and their interaction with sampling."""
from collections import Counter
from io import StringIO
import json
from types import SimpleNamespace

import pytest

from search_comp.data.qa_registry import QA_SOURCES
from search_comp.data.trajectory_filter import TrajectoryFilter, trajectory_metrics, validate_filter
from search_comp.data.trajectory_quality import ErrorSampling
from search_comp.experiments.qa_entry import NQ_PREPARE_SCHEMA
from search_comp.experiments.runtime import ROOT
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.workflows.trajectory_sampling import TrajectorySampling

SOURCE = QA_SOURCES['nq']


def sample():
    def turn(*ids):
        return dict(role='assistant', tool_calls=[dict(id=k) for k in ids])

    def search(key, docid):
        return dict(name='search', tool_call_id=key, result=json.dumps([dict(docid=docid, snippet='text')]))

    return dict(id='nq:train:train_1', question_id='key', error_counts=dict(tool_recovery=0), lengths={},
                api_messages=[turn('a', 'b'), turn('read'), turn('c')],
                tool_executions=[search('a', '1'), search('b', '2'),
                                 dict(name='get_document', tool_call_id='read',
                                      result=json.dumps(dict(docid='1', context_docids=['1', '3']))),
                                 search('c', '1')],
                generated_tokens=90, prediction='New York', final_response='Explanation: X [1, 3]')


def test_batch_read_and_thresholds():
    row = sample()
    metrics = trajectory_metrics(row)
    assert metrics == dict(search_calls=3, search_rounds=2, unique_doc_count=2, duplicate_doc_ratio=1/3,
                           post_citation_search_calls=1, generated_tokens=90, exact_answer_words=2)
    row['final_response'] = 'Explanation: X [1]'
    assert trajectory_metrics(row)['post_citation_search_calls'] == 1
    cfg = dict(mode='filter', max_search_calls=3, max_search_rounds=2, max_generated_tokens=90,
               max_duplicate_doc_ratio=1/3, max_post_citation_search_calls=1, max_exact_answer_words=2)
    assert not TrajectoryFilter(cfg, SOURCE).evaluate(row, 'train', None)['flags']
    row.pop('generated_tokens')
    cfg.update(max_search_calls=2, max_exact_answer_words=1)
    policy = TrajectoryFilter(cfg, SOURCE)
    assert set(policy.evaluate(row, 'train', None)['flags']) == {
        'max_search_calls', 'missing_generated_tokens', 'max_exact_answer_words'}
    assert not policy.evaluate(row, 'test', None)['rejected']
    assert not policy.evaluate(row, 'train', 'too_long')['in_scope']
    assert policy.summary()['counts']['rejected'] == 1


@pytest.mark.parametrize('bad', [dict(mode='oops'), dict(max_search_calls=True), dict(max_search_calls=-1),
                                 dict(max_duplicate_doc_ratio=1.01), dict(max_calls=3), dict(splits=['dev']),
                                 dict(exclude_ids='q'), dict(splits=[]), dict(mode='filter')])
def test_invalid_filter(bad):
    with pytest.raises(ValueError):
        validate_filter({'mode': 'audit', **bad}, SOURCE)


def test_launcher_defaults():
    settings = launcher_defaults(ROOT / 'scripts/data/nq/sh/04_prepare_sft.sh', NQ_PREPARE_SCHEMA)
    assert settings['TRAJECTORY_QUALITY_FILTER'] == dict(mode='filter', splits=['train'], max_search_calls=20)


@pytest.mark.parametrize('mode', ['audit', 'filter'])
def test_before_dedup_and_sampling(tmp_path, mode):
    config = dict(mode=mode, exclude_ids=['bad'])
    args = SimpleNamespace(seed=42, val_fraction=0, test_fraction=0, source=SOURCE, trajectory_quality_filter=config)
    stage = TrajectorySampling(tmp_path, ErrorSampling(), args)
    handles = {name: StringIO() for name in ('measurements', 'train', 'rejected')}
    try:
        for name, count in [('bad', 0), ('good', 1)]:
            row = dict(sample(), id=name, error_counts=dict(tool_recovery=count))
            stage.observe(row['error_counts'])
            stage.add(row, dict(tools={}, calls=4), None)
        stage.finish(handles, Counter(), lambda f, value: f.write(json.dumps(value) + '\n'))
    finally:
        stage.close()
    kept = json.loads(handles['train'].getvalue())
    assert kept['id'] == ('good' if mode == 'filter' else 'bad')
    assert 'trajectory_quality' not in kept
    rejected = json.loads(handles['rejected'].getvalue())
    assert rejected['rejection'] == ('trajectory_quality_filtered' if mode == 'filter' else 'duplicate_question')
    assert stage.quality_filter.summary()['counts']['flagged'] == 1


@pytest.mark.parametrize('calls', [19, 20, 21])
def test_triviaqa_search_limit(calls):
    row = sample()
    row['api_messages'][0]['tool_calls'] += [dict(id='a')] * (calls - 3)
    for mode in ('filter', 'audit'):
        policy = TrajectoryFilter(dict(mode=mode, splits=['train'], max_search_calls=20),
                                  QA_SOURCES['triviaqa'])
        for split in ('train', 'val', 'test'):
            decision = policy.evaluate(row, split, None)
            assert bool(decision['rejected']) == (mode == 'filter' and split == 'train' and calls > 20)
