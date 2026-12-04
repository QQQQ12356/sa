"""Explicit legacy zero assumptions preserve trajectories, provenance and judge fingerprints."""
import copy
import json
import runpy

import pytest

from search_comp.data.collected import SOURCE, normalize_collected
from search_comp.data.trajectory_quality import ErrorSampling, HISTORY_METRICS, error_counts
from search_comp.experiments.collection_history import fingerprint
from search_comp.experiments.runtime import ROOT, digest, read_json, write_json
from search_comp.experiments.shell_config import launcher_defaults
from search_comp.workflows.legacy_trajectory_zero import annotate_row, assume_legacy_zero
from search_comp.workflows.trajectory_bucket_report import bucket_report
from test_trajectory_quality import sample, write_rows


def known_error_row(number):
    row = sample(number)
    outcomes = [dict(attempt=1, failed=False, verdict=0)]
    row.update(collection_attempt=2, error_history=dict(
        version='attempt-history-v1', before_attempt=2, complete=True, outcomes=outcomes,
        outcomes_sha256=fingerprint(outcomes),
        counts=dict(incorrect_count=1, collection_fail_count=0, failure_count=1)))
    return row


def test_explicit_assumption_is_recomputed_by_prepare_and_real_history_wins():
    old = sample(1, recovered=1)
    old['error_history'] = dict(version='attempt-history-v1', complete=False, counts={})
    original = copy.deepcopy(old)
    updated, changed = annotate_row(old, reason='User requested legacy compatibility', source_sha256='a' * 64, line=1)
    assert changed and old == original
    counts = error_counts(updated)
    assert counts['tool_recovery'] == 1
    assert all(counts[name] == 0 for name in HISTORY_METRICS)
    normalized = normalize_collected(updated, recovery_policy='mask')
    assert normalized['error_counts'] == counts
    assert normalized['messages'] == old['messages']
    assert updated['error_history']['complete'] is False
    repeated, changed = annotate_row(updated, reason='second', source_sha256='b' * 64, line=1)
    assert not changed and repeated == updated
    stale = copy.deepcopy(updated)
    stale['error_history']['counts'] = dict(incorrect_count=1)
    with pytest.raises(ValueError, match='stale'):
        error_counts(stale)
    real = known_error_row(1)
    updated.update(collection_attempt=real['collection_attempt'], error_history=real['error_history'])
    assert error_counts(updated)['incorrect_count'] == 1
    assert error_counts(updated)['failure_count'] == 1


def test_known_or_partial_cached_counts_are_not_zeroed():
    for row in (known_error_row(1), dict(sample(2), error_counts=dict(incorrect_count=2, failure_count=None))):
        updated, changed = annotate_row(row, reason='legacy', source_sha256='a' * 64, line=1)
        assert not changed and updated == row


def prepared_fixture(directory):
    directory.mkdir()
    rows = [sample(1), sample(2), known_error_row(3)]
    policy = ErrorSampling(metric='incorrect_count').record()
    for row in rows:
        row['error_counts'] = error_counts(row)
        row['error_sampling'] = dict(metric='incorrect_count', bucket='unknown' if row['id'] != '3' else '1', split='train')
    for name in ('train', 'normalized'):
        write_rows(directory / f'{name}.jsonl', rows)
    for name in ('validation', 'test', 'rejected'):
        write_rows(directory / f'{name}.jsonl', [])
    write_rows(directory / 'measurements.jsonl', [dict(id=row['id'], question_id=row['question_id'],
        error_counts=row['error_counts'], split='train', rejection=None, error_metric='incorrect_count',
        error_bucket=row['error_sampling']['bucket']) for row in rows])
    write_json(directory / 'error_buckets.json', dict(policy=policy, input_buckets={'unknown': 2, '1': 1}))
    write_json(directory / 'manifest.json', dict(protocol=rows[0]['protocol'], error_sampling=policy,
        arguments=dict(source=SOURCE, output=str(directory)), counts=dict(train=3, validation=0, test=0)))
    return rows


def test_prepared_clone_moves_unknown_to_zero_and_preserves_selection(tmp_path):
    source = tmp_path / 'old'
    rows = prepared_fixture(source)
    checksums = {file.name: digest(file) for file in source.iterdir()}
    output = assume_legacy_zero(dataset_dir=source, profile='zero', reason='Legacy annotation was absent')
    assert checksums == {file.name: digest(file) for file in source.iterdir()}
    transformed = [json.loads(line) for line in (output / 'train.jsonl').read_text().splitlines()]
    assert [row['id'] for row in transformed] == ['1', '2', '3']
    for old, new in zip(rows, transformed):
        assert old['messages'] == new['messages'] and old['api_messages'] == new['api_messages']
    assert transformed[0]['error_sampling']['bucket'] == '0'
    assert transformed[2] == rows[2]
    assert (output / 'test.jsonl').read_bytes() == (source / 'test.jsonl').read_bytes()
    summary = read_json(output / 'error_buckets.json')
    assert summary['input_buckets'] == {'0': 2, '1': 1}
    assert summary['selection_preserved']
    assert all(row['ratio'] is None for row in summary['splits'])
    report = bucket_report(output, metric='incorrect_count')
    grouped = {row['bucket']: row for row in report['dataset'] if row['split'] == 'train'}
    assert grouped['0']['count'] == 2 and grouped['1']['count'] == 1 and grouped['unknown']['count'] == 0
    assert grouped['0']['legacy_assumed_count'] == 2 and grouped['1']['legacy_assumed_count'] == 0
    assert report['legacy_zero_annotation']['version'] == 'legacy-assumed-zero-v1'
    assert read_json(output / 'legacy_zero.json')['files']['train.jsonl']['annotated'] == 2
    assert read_json(output / 'job.json')['status'] == 'complete'
    again = assume_legacy_zero(dataset_dir=output, profile='zero_again', reason='Same compatibility')
    assert read_json(again / 'legacy_zero.json')['files']['train.jsonl']['annotated'] == 0
    assert (again / 'train.jsonl').read_bytes() == (output / 'train.jsonl').read_bytes()
    with pytest.raises(FileExistsError):
        assume_legacy_zero(dataset_dir=source, profile='zero', reason='duplicate')
    with pytest.raises(ValueError, match='new sibling'):
        assume_legacy_zero(dataset_dir=source, profile='old', reason='overwrite')


def test_judgment_clone_updates_hashes_and_is_accepted_by_40(tmp_path, monkeypatch):
    from search_comp.experiments import data as datasets
    from search_comp.workflows import prepare_openseeker
    source = tmp_path / 'judged'
    source.mkdir()
    row = sample(1)
    write_rows(source / 'verified.jsonl', [row])
    write_rows(source / 'scored.jsonl', [row, dict(sample(2), correctness='Incorrect', judge_score=0)])
    identity = dict(mode='official-read')
    write_json(source / 'manifest.json', dict(source=SOURCE, complete=True, count=2, correct=1,
        collection_identity=identity, verified_sha256=digest(source / 'verified.jsonl'),
        scored_sha256=digest(source / 'scored.jsonl')))
    output = assume_legacy_zero(dataset_dir=source / 'verified.jsonl', profile='judged_zero', reason='Legacy compatibility')
    manifest = read_json(output / 'manifest.json')
    assert manifest['verified_sha256'] == digest(output / 'verified.jsonl')
    assert manifest['scored_sha256'] == digest(output / 'scored.jsonl')
    assert manifest['complete'] and manifest['count'] == 2 and manifest['correct'] == 1
    converted = json.loads((output / 'verified.jsonl').read_text())
    assert normalize_collected(converted)['error_counts']['failure_count'] == 0
    calls = []
    monkeypatch.setattr(datasets, 'configure', lambda _: None)
    monkeypatch.setattr(datasets, 'ROOT', tmp_path)
    monkeypatch.setattr(prepare_openseeker, 'run', lambda args: calls.append(args))
    datasets.prepare_dataset(dataset_name=SOURCE, source=SOURCE, snapshot_dir=None,
        inputs=[str(output / 'verified.jsonl')], profile='new_training', models=['mock'],
        min_length=1, max_length=10000, correctness='Correct', observations='any', workers=1,
        seed=42, val_fraction=0, test_fraction=0, offline=True, environment={})
    assert calls[0].input == [output / 'verified.jsonl']


def test_collection_snapshot_does_not_copy_or_change_database(tmp_path):
    source = tmp_path / 'collection'
    source.mkdir()
    write_rows(source / 'trajectories.jsonl', [sample(1)])
    write_json(source / 'collection.json', dict(source=SOURCE, mode='official-read'))
    (source / 'state.sqlite').write_bytes(b'real collection state stays here')
    before = digest(source / 'state.sqlite')
    output = assume_legacy_zero(dataset_dir=source, profile='snapshot', reason='Old successful trajectory')
    assert not (output / 'state.sqlite').exists()
    assert digest(source / 'state.sqlite') == before
    row = json.loads((output / 'trajectories.jsonl').read_text())
    assert error_counts(row)['incorrect_count'] == 0
    assert read_json(output / 'legacy_zero.json')['kind'] == 'collection_snapshot'
    assert read_json(output / 'collection.json') == read_json(source / 'collection.json')


def test_invalid_judgment_fingerprint_is_not_reissued(tmp_path):
    source = tmp_path / 'bad'
    source.mkdir()
    write_rows(source / 'verified.jsonl', [sample(1)])
    write_json(source / 'manifest.json', dict(source=SOURCE, complete=True, verified_sha256='a' * 64))
    with pytest.raises(ValueError, match='fingerprint'):
        assume_legacy_zero(dataset_dir=source, profile='new', reason='legacy')
    assert not (tmp_path / 'new').exists()


def test_89_launcher_contract_and_python_entry(tmp_path, monkeypatch):
    script = ROOT / 'scripts/tools/py/89_assume_legacy_error_zero.py'
    namespace = runpy.run_path(str(script))
    settings = launcher_defaults(script.parent.parent / 'sh/89_assume_legacy_error_zero.sh', namespace['SCHEMA'])
    assert settings['PROFILE'] == 'legacy_assumed_zero_v1'
    source = tmp_path / 'old'
    prepared_fixture(source)
    for name, value in dict(SA_ENTRY='tools/89_assume_legacy_error_zero', SA_DATASET_DIR=str(source),
                            SA_PROFILE='migrated', SA_REASON='Test user instruction').items():
        monkeypatch.setenv(name, value)
    runpy.run_path(str(script), run_name='__main__')
    assert read_json(tmp_path / 'migrated/legacy_zero.json')['files']['train.jsonl']['annotated'] == 2


def test_old_measurements_without_split_recover_actual_kept_membership(tmp_path):
    source = tmp_path / 'old'
    prepared_fixture(source)
    measurements = []
    for line in (source / 'measurements.jsonl').read_text().splitlines():
        row = json.loads(line)
        row.pop('split')
        measurements.append(row)
    write_rows(source / 'measurements.jsonl', measurements)
    manifest = read_json(source / 'manifest.json')
    manifest.pop('error_sampling')
    write_json(source / 'manifest.json', manifest)
    output = assume_legacy_zero(dataset_dir=source, profile='new', reason='Old prepare schema')
    summary = read_json(output / 'error_buckets.json')
    assert summary['invalid'] == []
    assert sum(row['kept'] for row in summary['splits']) == 3
    assert summary['policy']['metric'] == 'incorrect_count'
