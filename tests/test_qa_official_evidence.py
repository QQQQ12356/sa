"""Exercise official archive formats through preparation, retrieval and isolation."""
import bz2
import io
import json
import sys
import tarfile
from types import SimpleNamespace
import zipfile

import pytest

from search_comp.data import musique_associations as associations
from search_comp.data.qa_registry import DATASETS, REPO, REVISION
from search_comp.experiments import mixed_data, qa_trajectories
from search_comp.experiments.runtime import digest, read_json, write_json
from search_comp.offline import qa, qa_evidence as evidence
from search_comp.offline.data import records
from search_comp.offline.index import LocalIndex, build_index
from test_mixed_data import parent, sample, read_rows
from test_musique_deepseek import environment as musique_environment


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


def tar_member(archive, name, body):
    data = body if isinstance(body, bytes) else body.encode('utf-8')
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


@pytest.fixture
def seed_guard(tmp_path, monkeypatch):
    filename = tmp_path / 'seeds.json'
    write_json(filename, dict(natural_questions=[dict(id=-123, question='Who is the reserved seed?')],
                             squad2=[dict(id='other-seed', question='Another heldout seed?')]))
    monkeypatch.setattr(associations, 'SHA256', digest(filename))
    source = dict(repo=associations.REPO, revision=associations.REVISION,
                  filename=associations.FILENAME, sha256=associations.SHA256)
    return associations.parse_exclusions(filename, source)


def install_guard(root, guard):
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    filename = raw / 'musique_dev_test_singlehop.json'
    write_json(filename, dict(natural_questions=[dict(id=-123, question='Who is the reserved seed?')],
                             squad2=[dict(id='other-seed', question='Another heldout seed?')]))
    write_json(raw / 'musique_associations.manifest.json',
               dict(guard['source'], version=associations.VERSION, local_file=filename.name))


@pytest.fixture(params=list(DATASETS))
def official_environment(request, tmp_path, monkeypatch, seed_guard):
    dataset, root = request.param, tmp_path / 'benchmark'
    upstream = tmp_path / 'upstream'
    for split in DATASETS[dataset]:
        questions = [dict(id='0', question='Where is Paris?' if split == 'train' else f'{split} protected?',
                          golden_answers=['France'])]
        if split == 'train':
            questions.extend([dict(id='1', question='Who is the RESERVED seed', golden_answers=['x']),
                              dict(id='2', question='An alternate question wording', golden_answers=['x'])])
        jsonl(upstream / dataset / f'{split}.jsonl', questions)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(
        HfApi=lambda: SimpleNamespace(dataset_info=lambda repo, revision: SimpleNamespace(sha=REVISION)),
        hf_hub_download=lambda repo, name, **kw: str(upstream / name)))
    qa.download(root, dataset, 'data')
    if dataset == 'nq':
        install_guard(root, seed_guard)
        filename = jsonl(tmp_path / 'evidence.jsonl', [
            dict(id='321', document=dict(title='Paris', url='https://en.wikipedia.org/wiki/Paris',
                tokens=dict(token=['<p>', 'Paris', 'is', 'in', 'France', '</p>'],
                            is_html=[True, False, False, False, False, True])),
                 question=dict(text='Where is Paris?'), annotations=[dict(poison='SECRET_LABEL')]),
            dict(example_id=-123, document_title='Paris', document_text='Paris is in France',
                 question_text='An alternate question wording', annotations=[dict(poison='SECRET_LABEL')])])
    elif dataset == 'hotpotqa':
        filename = tmp_path / 'wiki.tar.bz2'
        row = dict(id='123', title='Paris', text=[['Paris'], ['Paris is in France.']],
                   supporting_facts='SECRET_LABEL')
        with tarfile.open(filename, 'w:bz2') as archive:
            tar_member(archive, 'AA/wiki_00.bz2', bz2.compress((json.dumps(row) + '\n').encode()))
    elif dataset == 'triviaqa':
        filename = tmp_path / 'triviaqa-rc.tar.gz'
        with tarfile.open(filename, 'w:gz') as archive:
            tar_member(archive, 'qa/train.json', '{"answer":"SECRET_LABEL"}')
            tar_member(archive, 'evidence/wikipedia/Paris.txt', 'Paris\nParis is in France.')
            tar_member(archive, 'evidence/web/unlabelled.txt', 'Unlabelled\nAn unrelated evidence document.')
    else:
        filename = tmp_path / 'para_with_hyperlink.zip'
        row = dict(id='original', title='Paris', sentences=['Paris is in France.'],
                   mentions=[dict(poison='SECRET_LABEL')])
        with zipfile.ZipFile(filename, 'w') as archive:
            archive.writestr('para_with_hyperlink.jsonl', (json.dumps(row) + '\n') * 2)
    qa.download(root, dataset, 'corpus', corpus_path=filename)
    qa.prepare_environment(root, dataset, require_associations=True, corpus_chunk_words=1024)
    return dataset, root, filename


def test_official_formats_prepare_index_and_no_label_leak(official_environment):
    dataset, root, filename = official_environment
    rows, manifest = qa.prepared_environment(root, dataset, verify_corpus=True)
    assert manifest['corpus_source'] == 'official'
    assert not manifest['canonical_corpus']  # Explicit local imports cannot assert completeness.
    assert rows[0]['split'] != 'train'
    corpus = (root / 'prepared/corpus.jsonl').read_text(encoding='utf-8')
    assert 'SECRET_LABEL' not in corpus and '_source_question' not in corpus
    assert 'question_text' not in corpus and 'annotations' not in corpus
    build_index(root)
    qa.verify_environment_index(root, dataset)
    with LocalIndex(root / 'index.sqlite', verify=True) as index:
        found = index.search('Paris')
        assert found and 'France' in index.get(found[0]['docid'])['text']
    if dataset == 'nq':
        train = list(records(root / 'prepared/train.jsonl'))
        assert [r['query'] for r in train] == ['Where is Paris?']
        assert train[0]['original_nq_ids'] == ['321']
        assert manifest['excluded_related'] == 2  # Both normalized text and original NQ ID.
        assert manifest['association_guard_sha256']
    elif dataset == '2wikimultihopqa':
        assert manifest['duplicate_documents'] == 1
    elif dataset == 'triviaqa':
        assert manifest['documents'] == 2  # Keep unrelated evidence too.
    with pytest.raises(ValueError, match='source changed'):
        qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w')
    with filename.open('ab') as target:
        target.write(b'changed')
    with pytest.raises(ValueError, match='checksum changed'):
        qa.verify_download(root, dataset, 'corpus')


def test_chunking_stable_ids_and_early_close():
    closed = []
    def rows():
        try:
            yield dict(id='source-id', title='Title', text='one two three four five', sentences=['all'],
                       source_url='url', _source_question=dict(id='123', query='Question?'))
        finally:
            closed.append(True)
    chunks = evidence.chunk_documents(rows(), 2)
    first = next(chunks)
    assert first['id'] == 'source-id:w2:0' and first['text'] == 'one two'
    assert first['_source_question']['id'] == '123' and first['sentences'] == []
    chunks.close()
    assert closed == [True]
    assert [r['text'] for r in evidence.chunk_documents(rows(), 2)] == ['one two', 'three four', 'five']
    with pytest.raises(ValueError, match='CHUNK_WORDS'):
        list(evidence.chunk_documents(rows(), -1))


def test_nq_official_shards_are_all_pinned_and_skip_duplicate_config(tmp_path, monkeypatch):
    names = ['default/train-00000-of-00001.parquet', 'default/validation-00000-of-00001.parquet']
    calls = []
    class API:
        def dataset_info(self, repo, revision):
            assert repo == evidence.NQ_REPO and revision == evidence.NQ_REVISION
            return SimpleNamespace(sha=evidence.NQ_REVISION)
        def list_repo_files(self, repo, **kw):
            assert kw['revision'] == evidence.NQ_REVISION
            return names + ['dev/validation-00000.parquet', 'README.md']
    def fetch(repo, name, **kw):
        assert repo == evidence.NQ_REPO and kw['revision'] == evidence.NQ_REVISION
        calls.append(name)
        path = tmp_path / name.replace('/', '-')
        path.write_bytes(b'parquet fixture bytes')
        return path
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(HfApi=API, hf_hub_download=fetch))
    resource = evidence.download(tmp_path, 'nq')
    assert calls == names and resource['repo'] == evidence.NQ_REPO
    evidence.verify(resource, 'nq')
    resource['repo'] = 'untrusted/repo'
    with pytest.raises(ValueError, match='repository'):
        evidence.verify(resource, 'nq')


@pytest.mark.parametrize('dataset', ['hotpotqa', 'triviaqa', '2wikimultihopqa'])
def test_official_release_urls_archives_and_checksums(tmp_path, monkeypatch, dataset):
    from search_comp.experiments import runtime
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    def fetch(url, path, md5):
        assert url == evidence.URLS[dataset][1]
        assert md5 == (evidence.WIKI_MD5 if dataset == 'hotpotqa' else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        if dataset == '2wikimultihopqa':
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('para_with_hyperlink.jsonl', '{}\n')
        else:
            with tarfile.open(path, 'w:gz') as archive:
                tar_member(archive, 'empty.txt', 'body')
    monkeypatch.setattr(evidence, 'download_file', fetch)
    resource = evidence.download(tmp_path, dataset)
    assert resource['kind'] == 'official-release'
    evidence.verify(resource, dataset)
    with pytest.raises(ValueError, match='CORPUS_REVISION'):
        evidence.download(tmp_path, dataset, revision='arbitrary-tag')


def test_association_match_provenance_and_guard_tampering(tmp_path, seed_guard):
    install_guard(tmp_path, seed_guard)
    guard = associations.load_exclusions(tmp_path, required=True)
    matcher = associations.AssociationMatcher(associations.merge_guards([guard]))
    assert matcher.matches(dict(question='Ｗｈｏ is the RESERVED seed!!!'))
    assert matcher.matches(dict(question='Different wording', original_nq_ids=['-123']), 'nq')
    assert not matcher.matches(dict(question='Different wording', upstream_id='-123'), 'triviaqa')
    guard['source']['filename'] = 'another-file.json'
    with pytest.raises(ValueError, match='provenance'):
        associations.merge_guards([guard])
    (tmp_path / 'raw/musique_dev_test_singlehop.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum'):
        associations.load_exclusions(tmp_path, required=True)


def test_association_download_pins_release_and_rejects_wrong_bytes(tmp_path, monkeypatch, seed_guard):
    fixture = tmp_path / 'source'
    install_guard(fixture, seed_guard)
    filename = fixture / 'raw/musique_dev_test_singlehop.json'
    def fetch(repo, name, **kw):
        assert (repo, name, kw['revision']) == (associations.REPO, associations.FILENAME, associations.REVISION)
        return filename
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=fetch))
    root = tmp_path / 'download'
    guard = associations.download_exclusions(root)
    assert guard['source_ids']['nq'] == ['-123']
    assert associations.download_exclusions(root) == guard
    filename.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='checksum mismatch'):
        associations.download_exclusions(tmp_path / 'bad')


def test_asset_phase_rejects_changed_chunk_configuration(official_environment, tmp_path, monkeypatch):
    import shutil
    from search_comp.experiments import runtime
    dataset, root, _ = official_environment
    destination = tmp_path / 'cli/artifacts/benchmarks' / dataset / 'official_v1'
    shutil.copytree(root, destination)
    monkeypatch.setattr(runtime, 'ROOT', tmp_path / 'cli')
    monkeypatch.setattr(runtime, 'configure', lambda _: None)
    settings = dict(dataset=dataset, version='official_v1', phase='index', revision=None,
                    title_weight=1., index_repo=None, index_revision=None, environment={})
    with pytest.raises(ValueError, match='CHUNK_WORDS differs'):
        qa.prepare_assets(**settings, corpus_chunk_words=100)
    qa.prepare_assets(**settings, corpus_chunk_words=1024)
    assert qa.verify_environment_index(destination, dataset)['count'] > 0
    settings['phase'] = 'verify'
    with pytest.raises(ValueError, match='CHUNK_WORDS differs'):
        qa.prepare_assets(**settings, corpus_chunk_words=100)
    qa.prepare_assets(**settings, corpus_chunk_words=1024)


def test_zero_weight_musique_still_excludes_nq_seed_and_id(tmp_path, monkeypatch, seed_guard):
    nq = 'nq-deepseek-trajectories'
    mq = 'musique-deepseek-trajectories'
    first = parent(tmp_path, nq, train=[sample('keep'), sample('Who is the RESERVED seed'),
        dict(sample('Different wording'), original_nq_ids=['-123'])])
    second = parent(tmp_path, mq, train=[sample('unused')])
    manifest = read_json(second / 'manifest.json')
    manifest['isolation'] = dict(association_guard=seed_guard)
    write_json(second / 'manifest.json', manifest)
    monkeypatch.setattr(mixed_data, 'ROOT', tmp_path)
    mixed_data.mix_datasets(datasets={nq: first, mq: second}, profile='mix', tokenizer='mock',
                            max_length=100, ratio='1:0', seed=42)
    output = tmp_path / 'artifacts/datasets/mixed/prepared/mix'
    assert [r['question'] for r in read_rows(output, 'train')] == ['keep']
    result = read_json(output / 'manifest.json')
    assert result['excluded']['musique_singlehop_association'] == 2
    qa_trajectories.validate_isolation(output, result)
    jsonl(output / 'train.jsonl', [sample('Who is the RESERVED seed')])
    with pytest.raises(ValueError, match='single-hop associations'):
        qa_trajectories.validate_isolation(output, result)


@pytest.mark.parametrize('ratio', ['1:0', '0:1', '1:1'])
def test_nq_musique_mix_requires_guard_even_with_zero_weight(tmp_path, monkeypatch, ratio):
    nq, mq = 'nq-deepseek-trajectories', 'musique-deepseek-trajectories'
    first = parent(tmp_path, nq, train=[sample('NQ train')])
    second = parent(tmp_path, mq, train=[sample('MuSiQue train')])
    monkeypatch.setattr(mixed_data, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='association guard'):
        mixed_data.mix_datasets(datasets={nq: first, mq: second}, profile='mix', tokenizer='mock',
                                max_length=100, ratio=ratio, seed=42)
    assert not (tmp_path / 'artifacts/datasets/mixed/prepared/mix').exists()


@pytest.mark.parametrize('embedded', [False, True])
def test_musique_evaluation_rejects_nq_seed_before_generation(
        musique_environment, tmp_path, monkeypatch, seed_guard, embedded):
    from search_comp.experiments import benchmarks
    root = musique_environment
    training_run = tmp_path / 'trained'
    training_run.mkdir()
    train = jsonl(training_run / 'train.jsonl', [dict(sample('Different wording'), original_nq_ids=['-123'])])
    spec = dict(method='plain', dataset_name='nq-deepseek-trajectories',
                training_config=dict(train_data_path=str(train)),
                data_fingerprints=dict(train_data_path=digest(train)))
    if embedded:
        spec['dataset_manifest'] = dict(isolation=dict(association_guard=seed_guard))
    else:
        install_guard(root, seed_guard)
    write_json(training_run / 'job.json', dict(operation='train', status='complete'))
    write_json(training_run / 'experiment.json', spec)
    monkeypatch.setattr(benchmarks, 'configure', lambda _: None)
    with pytest.raises(ValueError, match='overlaps training single-hop seed'):
        benchmarks.evaluate(method='plain', benchmark='musique', benchmark_dir=root,
            training_run=training_run, model_path=None, prompt_data=None, run_name='blocked',
            generation=dict(prompt_profile='official', allow_visit=True), environment={})
    if not embedded:
        (root / 'raw/musique_associations.manifest.json').unlink()
        with pytest.raises(ValueError, match='download-associations'):
            benchmarks.evaluate(method='plain', benchmark='musique', benchmark_dir=root,
                training_run=training_run, model_path=None, prompt_data=None, run_name='missing',
                generation=dict(prompt_profile='official', allow_visit=True), environment={})
