"""Native SFT/inference parity, archive migration and immutable data contracts."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from search_comp.data import qwen_native as native
from search_comp.data.openseeker import encode, normalize, validate, OpenSeekerDataset
from search_comp.evaluation.qwen_native_browser import encode_prompt, render_prompt, system_prompt
from search_comp.experiments.browser_teacher import API_HISTORY_VERSION


class NativeTokenizer:
    """Small deterministic template with native fields, grouped tool replies and reasoning."""
    name_or_path = 'test-native'
    chat_template = 'test-native-template-v1'
    backend_tokenizer = SimpleNamespace(to_str=lambda: '{"model":"characters"}')

    def __len__(self):
        return 1114112

    def apply_chat_template(self, messages, *, tools, add_generation_prompt, **kwargs):
        text = '<|im_start|>system\n' + json.dumps(tools) + messages[0]['content'] + '<|im_end|>\n'
        for message in messages[1:]:
            role, content = message['role'], message['content'].strip()
            text += '<|im_start|>' + role + '\n'
            if role == 'assistant':
                text += '<think>\n' + message.get('reasoning_content', '').strip() + '\n</think>\n\n'
            text += content
            for call in message.get('tool_calls', []):
                text += '<tool_call>' + json.dumps(call['function']) + '</tool_call>'
            text += '<|im_end|>\n'
        return text + ('<|im_start|>assistant\n<think>\n' if add_generation_prompt else '')

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def __call__(self, text, **kwargs):
        return dict(input_ids=self.encode(text), offset_mapping=[(i, i + 1) for i in range(len(text))])


def trajectory():
    call = dict(id='a', type='function', function=dict(name='browser.search', arguments={'query': 'France'}))
    return dict(protocol=native.VERSION, call_protocol='qwen-native', answer='Paris',
                messages=[dict(role='system', content=system_prompt('2026-12-02')),
                          dict(role='user', content='Capital? <tool_response>quoted user text</tool_response>'),
                          dict(role='assistant', content='', reasoning_content='Look for evidence.', tool_calls=[call]),
                          dict(role='tool', content=' Paris is the capital. ', tool_call_id='a'),
                          dict(role='assistant', content='Exact Answer: Paris', reasoning_content='Evidence supports Paris.')])


def assert_parity(tokenizer, row):
    validate(row)
    sample = encode(row['messages'], tokenizer, call_protocol='qwen-native', return_loss_segment_ids=True)
    inference = encode_prompt(tokenizer, row['messages'], beacon=True, generation_prompt=False)
    assert sample['input_ids'] == inference['input_ids']
    assert sample['regions'] == inference['regions']
    assert sample['n_searches'] == 1
    assert len(sample['regions']) == 1
    for begin, end in sample['regions']:
        assert all(label == -100 for label in sample['labels'][begin:end])
    for index, message in enumerate(row['messages']):
        if message['role'] == 'assistant':
            before = encode_prompt(tokenizer, row['messages'][:index])['input_ids']
            after = tokenizer.encode(render_prompt(tokenizer, row['messages'][:index + 1], generation_prompt=False))
            assert sample['input_ids'][:len(before)] == before
            assert sample['labels'][len(before):len(after)] == sample['input_ids'][len(before):len(after)]
    assert all(segment >= 0 if label != -100 else segment == -1
               for label, segment in zip(sample['labels'], sample['loss_segment_ids']))
    return sample


def test_native_training_and_inference_share_prefixes_targets_and_regions():
    row = trajectory()
    sample = assert_parity(NativeTokenizer(), row)
    assert sample['input_ids'][:20] == list(map(ord, render_prompt(NativeTokenizer(), row['messages'])[:20]))
    assert normalize(row) is row


def test_long_observations_are_processed_identically_without_changing_archive():
    row = trajectory()
    row['messages'][3]['content'] = 'e' * 15000 + 'SECRET_TAIL'
    before = copy.deepcopy(row)
    sample = assert_parity(NativeTokenizer(), row)
    text = ''.join(map(chr, sample['input_ids']))
    assert 'SECRET_TAIL' not in text and '...[truncated]' in text
    assert row == before


def test_v3_archive_upgrade_keeps_api_transcript_and_normalizes_only_transport():
    row = trajectory()
    api = copy.deepcopy(row['messages'])
    call = api[2]['tool_calls'][0]
    call['function']['name'] = 'browser_search'
    call['function']['arguments'] = json.dumps(call['function']['arguments'])
    legacy = dict(row, protocol='openseeker-chatml-v3-original-answer', api_messages=api,
                  api_history_version=API_HISTORY_VERSION)
    original = copy.deepcopy(legacy)
    converted = native.from_api(legacy)
    assert converted['messages'][0]['content'] == api[0]['content']
    assert converted['messages'][2]['tool_calls'][0]['function']['name'] == 'browser.search'
    assert converted['messages'][3]['role'] == 'tool'
    assert legacy == original
    assert converted['api_messages'] == api
    from search_comp.experiments.collection_store import trajectory_fingerprint
    assert trajectory_fingerprint(legacy) == trajectory_fingerprint(converted)
    assert_parity(NativeTokenizer(), converted)
    legacy['api_messages'][3]['content'] = 'e' * 13000
    with pytest.raises(ValueError, match='oversized observations'):
        native.from_api(legacy)


def test_template_that_rewrites_history_is_rejected():
    class RewritingTokenizer(NativeTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return str(len(messages)) + super().apply_chat_template(messages, **kwargs)
    with pytest.raises(ValueError, match='training/inference prefix'):
        encode(trajectory()['messages'], RewritingTokenizer(), call_protocol='qwen-native')


def test_training_dataset_checks_native_template_contract(tmp_path):
    row = trajectory()
    filename = tmp_path / 'train.jsonl'
    filename.write_text(json.dumps(row) + '\n', encoding='utf-8')
    manifest = dict(native_encoding={'test-native': native.encoding_contract(NativeTokenizer())})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    sample = OpenSeekerDataset(filename, NativeTokenizer(), max_length=10000)[0]
    assert sample['input_ids'] == encode_prompt(NativeTokenizer(), row['messages'], generation_prompt=False)['input_ids']
    tokenizer = NativeTokenizer()
    tokenizer.chat_template = 'changed'
    with pytest.raises(ValueError, match='template/context changed'):
        OpenSeekerDataset(filename, tokenizer)[0]


@pytest.mark.parametrize('change', ['system', 'tool_id', 'missing_result'])
def test_native_structure_rejects_mismatched_system_and_tools(change):
    row = trajectory()
    if change == 'system':
        row['messages'][0]['content'] += '\nExtra instructions'
    elif change == 'tool_id':
        row['messages'][3]['tool_call_id'] = 'wrong'
    else:
        del row['messages'][3]
    with pytest.raises(ValueError):
        validate(row)


def test_native_citations_must_resolve_to_visible_evidence():
    row = trajectory()
    row['messages'][3]['content'] = '[0] Evidence\nL0: Paris is the capital.'
    row['messages'][-1]['content'] = 'Explanation: Evidence 【0†L0】 [0].\nExact Answer: Paris'
    validate(row)
    row['messages'][-1]['content'] = 'Explanation: Evidence 【0†L99】.\nExact Answer: Paris'
    with pytest.raises(ValueError, match='unseen browser lines'):
        validate(row)
    row['messages'][-1]['content'] = 'Explanation: Evidence [99].\nExact Answer: Paris'
    with pytest.raises(ValueError, match='unseen browser evidence'):
        validate(row)


def test_evaluation_inherits_date_and_rejects_context_or_retrieval_drift(tmp_path):
    from search_comp.experiments.benchmarks import native_evaluation_options
    environment = dict(benchmark_dir=str(tmp_path), retriever='bm25', topk=15, max_turns=200,
                       tool_count=4096, vector_index_dir=None, embedding_model_path=None)
    manifest = dict(protocol=native.VERSION, native_system=system_prompt('2026-12-02'),
                    native_environment=environment)
    generation = dict(environment, prompt_profile='qwen-native', observation_window=0, prompt_date=None)
    result = native_evaluation_options(manifest, generation, 'browsecomp-plus', tmp_path)
    assert result['prompt_date'] == '2026-12-02'
    assert generation['prompt_date'] is None
    for change in [dict(prompt_date='2026-12-03'), dict(observation_window=5),
                   dict(prompt_profile='original'), dict(topk=5), dict(retriever='qwen3-embedding-8b')]:
        with pytest.raises(ValueError):
            native_evaluation_options(manifest, dict(generation, **change), 'browsecomp-plus', tmp_path)
    legacy = dict(protocol='openseeker-chatml-v3-original-answer', prompt_modes={'qwen-native': 1})
    with pytest.raises(ValueError, match='ChatML'):
        native_evaluation_options(legacy, generation, 'browsecomp-plus', tmp_path)


def test_training_rejects_legacy_native_prepared_before_loading_models(tmp_path):
    from search_comp.experiments.training import resolve_training
    from search_comp.data.collected import SOURCE
    manifest = dict(protocol='openseeker-chatml-v3-original-answer', prompt_modes={'qwen-native': 1})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='prepared again with 40'):
        resolve_training('plain', SOURCE, tmp_path, 'model', 'qwen35', {}, {})


def test_checkpoint_tokenizer_and_corpus_must_match_training(tmp_path):
    tokenizer = NativeTokenizer()
    index = dict(corpus_sha256='original-corpus')
    spec = dict(training_config=dict(model_name_or_path='test-native'), dataset_manifest=dict(
        protocol=native.VERSION, native_encoding={'test-native': native.encoding_contract(tokenizer)},
        native_environment=dict(index=index)))
    (tmp_path / 'experiment.json').write_text(json.dumps(spec), encoding='utf-8')
    native.verify_evaluation_tokenizer(tokenizer, tmp_path, index)
    with pytest.raises(ValueError, match='corpus/index fingerprints'):
        native.verify_evaluation_tokenizer(tokenizer, tmp_path, dict(corpus_sha256='replacement'))
    tokenizer.chat_template = 'replacement'
    with pytest.raises(ValueError, match='tokenizer/template/context'):
        native.verify_evaluation_tokenizer(tokenizer, tmp_path, index)


def test_invalid_legacy_browser_rows_can_retry_without_losing_attempts(tmp_path):
    from search_comp.experiments.collection_store import CollectionStore
    identity = dict(mode='qwen-native', system=system_prompt('2026-12-02'))
    store = CollectionStore(tmp_path / 'state.sqlite', identity)
    try:
        store.add([dict(id='q', query='Capital?', answer='Paris')])
        key = store.candidates(True)[0][0]
        store.claim(key)
        old = dict(id='q', status='completed', call_protocol='qwen-native', messages=[],
                   api_history_version='legacy-text', api_messages=[])
        store.finish(key, old)
        assert store.count() == 1
        assert store.invalidate_browser_rows() == 1
        assert store.count() == 0
        assert store.candidates(True)[0][0] == key
        original = json.loads(store.db.execute('SELECT result FROM question_attempts').fetchone()[0])
        assert original['status'] == 'completed'
        assert original['api_history_version'] == 'legacy-text'
        store.export(tmp_path)
        failed = json.loads((tmp_path / 'failures.jsonl').read_text(encoding='utf-8'))
        assert failed['error'] == 'native_archive_requires_recollection'
    finally:
        store.close()


def test_verified_preparation_plain_beacon_loading_and_contracts(tmp_path, monkeypatch):
    """Run the complete verified-data pipeline without a GPU or external API."""
    from search_comp.data.collected import SOURCE
    from search_comp.data.openseeker import question_key
    from search_comp.experiments import data as jobs
    from search_comp.experiments import training
    from search_comp.experiments.collection_store import fingerprint
    from search_comp.workflows import prepare_openseeker as prepare
    from search_comp.experiments.runtime import digest

    identity = dict(source=SOURCE, mode='qwen-native', system=system_prompt('2026-12-02'),
                    benchmark_dir=str(tmp_path), retriever='bm25', topk=15, max_turns=200, tool_count=4096)
    row = dict(trajectory(), id='q1', question='Capital?', query='Capital?', question_id=question_key('Capital?'),
               source=SOURCE, status='completed', correctness='Correct', judge_score=1,
               retrieved_docids=['d1'], tool_call_counts={'browser.search': 1},
               collection_revision=fingerprint(identity))
    row['messages'][1]['content'] = 'Capital?'
    verified = tmp_path / 'verified.jsonl'
    verified.write_text(json.dumps(row) + '\n', encoding='utf-8')
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(
        source=SOURCE, complete=True, verified_sha256=digest(verified), collection_identity=identity)), encoding='utf-8')
    tokenizer = NativeTokenizer()

    def initialize(*args):
        prepare.TOKENIZERS = {'test-native': tokenizer}

    class InlinePool:
        def __init__(self, workers, initializer, initargs):
            initializer(*initargs)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def map(self, function, items, **kwargs):
            return map(function, items)

    monkeypatch.setattr(jobs, 'ROOT', tmp_path)
    monkeypatch.setattr(jobs, 'configure', lambda value: None)
    monkeypatch.setattr(prepare, 'initialize', initialize)
    monkeypatch.setattr(prepare, 'ProcessPoolExecutor', InlinePool)
    jobs.prepare_dataset(dataset_name=SOURCE, source=SOURCE, snapshot_dir=None, inputs=[str(verified)],
                         profile='native', models=['test-native'], max_length=10000, min_length=1,
                         correctness='Correct', observations='with', workers=1, seed=42,
                         val_fraction=0, test_fraction=0, offline=True, environment={})
    directory = tmp_path / 'artifacts/datasets' / SOURCE / 'prepared/native'
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['protocol'] == native.VERSION
    assert manifest['counts']['train'] == 1
    assert manifest['tools'] == {'browser.search': 1}
    assert manifest['native_system'] == identity['system']
    assert manifest['native_environment']['topk'] == 15
    assert manifest['native_encoding']['test-native'] == native.encoding_contract(tokenizer)
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: tokenizer)
    for method in ('plain', 'beacon'):
        cfg, _, _ = training.resolve_training(method, SOURCE, directory, 'test-native', 'qwen35',
                                              dict(max_length=10000), {})
        sample = OpenSeekerDataset(cfg['train_data_path'], tokenizer, max_length=10000)[0]
        assert sample['input_ids'] == assert_parity(tokenizer, row)['input_ids']


def test_official_baseline_tokenizer_parity_when_available():
    """Download tokenizer files only; this integration test never loads weights."""
    import os
    location = Path(os.environ.get('QWEN_NATIVE_TEST_TOKENIZER',
                                  Path(__file__).resolve().parents[1] / 'artifacts/test-tokenizers/qwen35-baseline'))
    if not (location / 'tokenizer.json').is_file():
        pytest.skip('set QWEN_NATIVE_TEST_TOKENIZER to the baseline tokenizer directory')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    contract = native.encoding_contract(tokenizer)
    row = trajectory()
    sample = assert_parity(tokenizer, row)
    text = render_prompt(tokenizer, row['messages'], generation_prompt=False)
    assert '<function=browser.search>' in text
    assert 'Exact Answer: Paris' in tokenizer.decode([v for v in sample['labels'] if v != -100])
    assert native.encoding_contract(tokenizer)['tokenizer_sha256']
    tokenizer.pad_token = tokenizer.eos_token
    assert native.encoding_contract(tokenizer) == contract
    from search_comp.evaluation.qwen_native_browser import parse_assistant
    message = dict(role='assistant', content='', reasoning_content='Check.', tool_calls=[
        dict(id='s', type='function', function=dict(name='browser.search', arguments={'query': '"exact phrase"'})),
        dict(id='o', type='function', function=dict(name='browser.open', arguments={'id': 'https://example.org',
                                                                               'view_source': True}))])
    before = render_prompt(tokenizer, row['messages'][:2])
    after = render_prompt(tokenizer, row['messages'][:2] + [message], generation_prompt=False)
    parsed = parse_assistant(after[len(before):].removesuffix('<|im_end|>\n'), 1)
    assert [c['function'] for c in parsed['tool_calls']] == [c['function'] for c in message['tool_calls']]
