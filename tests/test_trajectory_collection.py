"""Collection persistence, real tool execution and independent judgment contracts."""
from contextlib import ExitStack
import json
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from search_comp.data.collected import SOURCE, normalize_collected
from search_comp.data.openseeker import VERSION, question_key
from search_comp.experiments import trajectory_collection as tc
from search_comp.experiments.runtime import ROOT, digest, write_json
from search_comp.experiments.shell_config import launcher_defaults


def response(content, *, reason='stop', reasoning='Search evidence.', tokens=12):
    return dict(choices=[dict(message=dict(content=content, reasoning_content=reasoning), finish_reason=reason)],
                usage=dict(completion_tokens=tokens))


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def sample(self):
        args = SimpleNamespace(prompt_profile='official', allow_visit=False, collection_mode='official')
        tools = Mock(retrieved={'d1'}, visited=set(), counts={'search': 1}, trace=[])
        tools.execute.return_value = [dict(role='user', content='<tool_response>[{"docid":"d1","snippet":"Paris"}]</tool_response>')]
        teacher = Mock(side_effect=[response('<tool_call>{"name":"search","arguments":{"query":"France"}}</tool_call>'),
                                    response('Explanation: evidence [d1].\nExact Answer: Paris\nConfidence: 99%')])
        result = tc.collect_one(dict(id='q1', query='Capital of France?', answer='Paris'), 'system', args,
                                teacher, tools, max_turns=4, max_total_tokens=100, max_history_chars=10000)
        return result, teacher, tools

    def test_tools_reasoning_and_answer_are_preserved_without_gold_in_request(self):
        result, teacher, tools = self.sample()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['prediction'], 'Paris')
        self.assertEqual(result['generated_tokens'], 24)
        self.assertIn('<think>Search evidence.</think>', result['messages'][2]['content'])
        self.assertEqual(len(result['api_responses']), 2)
        self.assertEqual(tools.execute.call_args.args[0][0]['name'], 'search')
        self.assertNotIn('answer', teacher.call_args.args[0][0])
        self.assertEqual(result['question_id'], question_key('Capital of France?'))

    def test_api_history_reuses_exact_prefix_without_training_think_wrappers(self):
        snapshots = []
        events = []
        action = '<tool_call>{"name":"search","arguments":{"query":"France"}}</tool_call>'
        first = response(action, reasoning='Check the capital.\nKeep original reasoning.')
        first['usage'].update(prompt_tokens=100, prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20)
        second = response('Explanation: corpus [d1].\nExact Answer: Paris\nConfidence: 99%')
        second['usage'].update(prompt_tokens=150, prompt_cache_hit_tokens=100, prompt_cache_miss_tokens=50)
        responses = iter((first, second))

        def teacher(messages, budget):
            snapshots.append(json.loads(json.dumps(messages)))
            return next(responses)

        args = SimpleNamespace(prompt_profile='official', allow_visit=False, collection_mode='official')
        tools = Mock(retrieved={'d1'}, visited=set(), counts={'search': 1}, trace=[])
        tools.execute.return_value = [dict(role='user', content='<tool_response>[{"docid":"d1","snippet":"Paris"}]</tool_response>')]
        result = tc.collect_one(dict(id='q1', query='Capital?', answer='Paris'), 'fixed system', args,
            teacher, tools, max_turns=3, max_total_tokens=100, max_history_chars=10000,
            progress=lambda event, **fields: events.append((event, fields)))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(snapshots[1][:len(snapshots[0])], snapshots[0])
        self.assertEqual(snapshots[1][2]['content'], action)
        self.assertEqual(snapshots[1][2]['reasoning_content'], first['choices'][0]['message']['reasoning_content'])
        self.assertNotIn('<think>', snapshots[1][2]['content'])
        self.assertIn('<think>', result['messages'][2]['content'])
        self.assertEqual(result['api_messages'][:len(snapshots[1])], snapshots[1])
        self.assertEqual(result['usage']['prompt_tokens'], 250)
        self.assertEqual(result['usage']['prompt_cache_hit_tokens'], 180)
        self.assertEqual(result['usage']['prompt_cache_miss_tokens'], 70)
        self.assertAlmostEqual(result['usage']['cache_hit_rate'], 180 / 250)
        self.assertEqual([event for event, _ in events], ['api', 'response', 'tools', 'tools_done', 'api', 'response'])

    def test_progress_heartbeat_while_api_waits_and_reports_resume_baseline(self):
        from search_comp.experiments.collection_progress import CollectionProgress
        now = [0.0]
        lines = []
        archive = self.directory / 'job'
        archive.mkdir()
        progress = CollectionProgress(self.directory, 10, 4, 5, archive=archive,
                                      clock=lambda: now[0], emit=lines.append)
        progress.start('key', 'q1')
        progress.event('key', 'api', turn=1)
        progress.tick()
        now[0] = 6
        report = progress.tick()
        self.assertEqual(report['completed'], 4)
        self.assertEqual(report['reused'], 4)
        self.assertEqual(report['in_flight'], 1)
        self.assertEqual(report['active'][0]['stage'], 'api')
        self.assertEqual(report['active'][0]['stage_seconds'], 6)
        self.assertIsNone(report['eta_seconds'])
        self.assertIn('cache_rate=unknown', lines[-1])
        progress.event('key', 'response', turn=1, usage=dict(prompt_tokens=100, completion_tokens=10,
                       prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20))
        progress.tick()
        progress.finish('key', dict(status='completed'))
        report = progress.tick(force=True)
        self.assertEqual(report['completed'], 5)
        self.assertEqual(report['finished_this_run'], 1)
        self.assertAlmostEqual(report['usage']['cache_hit_rate'], 0.8)
        self.assertEqual(report['in_flight'], 0)
        self.assertEqual(report, json.loads((archive / 'progress.json').read_text()))
        self.assertEqual(report, json.loads((self.directory / 'progress.json').read_text()))

    def test_missing_cache_usage_is_unknown_not_a_reported_miss(self):
        from search_comp.experiments.collection_progress import UsageCounter
        counter = UsageCounter()
        counter.add(dict(completion_tokens=12))
        counter.add(dict(prompt_cache_hit_tokens=50))  # incomplete telemetry
        self.assertIsNone(counter.snapshot()['cache_hit_rate'])
        self.assertEqual(counter.snapshot()['cache_reported_requests'], 0)
        counter.add(dict(prompt_tokens=100, prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=100))
        self.assertEqual(counter.snapshot()['cache_hit_rate'], 0)
        self.assertEqual(counter.snapshot()['cache_reported_requests'], 1)
        self.assertEqual(counter.snapshot()['requests'], 3)

    def test_length_and_unclosed_answers_never_become_completed(self):
        args = SimpleNamespace(prompt_profile='original', collection_mode='original')
        for reply in (response('Paris', reason='length'), response('<answer>Paris')):
            with self.subTest(reply=reply):
                result = tc.collect_one(dict(id='q', query='Capital?', answer='Paris'), 'system', args,
                    Mock(return_value=reply), Mock(retrieved=set(), visited=set(), counts={}, trace=[]),
                    max_turns=2, max_total_tokens=100, max_history_chars=10000)
                self.assertEqual(result['status'], 'failed')
                self.assertEqual(result['prediction'], '')

    def test_persistent_dedup_resume_and_identity_conflicts(self):
        filename = self.directory / 'state.sqlite'
        store = tc.CollectionStore(filename, dict(mode='official', temperature=1))
        rows = [dict(id='q1', query='Which city?', answer='Paris'),
                dict(id='q2', query=' WHICH  CITY? ', answer='Paris')]
        store.add(rows)
        self.assertEqual(len(store.candidates(False)), 1)
        key = store.candidates(False)[0][0]
        store.claim(key)
        store.close()
        store = tc.CollectionStore(filename, dict(mode='official', temperature=1))
        self.assertEqual(len(store.candidates(False)), 1)
        store.finish(key, dict(status='failed'))
        self.assertFalse(store.candidates(False))
        self.assertEqual(len(store.candidates(True)), 1)
        store.finish(key, dict(status='completed', id='q1'))
        store.export(self.directory)
        self.assertEqual(store.count(), 1)
        self.assertFalse(store.candidates(True))
        self.assertEqual(json.loads((self.directory / 'trajectories.jsonl').read_text())['id'], 'q1')
        store.close()
        with self.assertRaisesRegex(ValueError, 'identity'):
            tc.CollectionStore(filename, dict(mode='original'))

    def test_legacy_database_resumes_after_code_and_sampling_changes(self):
        filename = self.directory / 'legacy.sqlite'
        original = dict(source=SOURCE, mode='official', system='fixed',
                        code_sha256={'report.py': 'old'}, teacher={'temperature': 1})
        question = dict(id='q1', query='Which city?', answer='Paris')
        key = question_key(question['query'])
        with sqlite3.connect(filename) as db:
            db.execute('CREATE TABLE identity(value TEXT NOT NULL)')
            db.execute('CREATE TABLE questions(key TEXT PRIMARY KEY,question TEXT,status TEXT,result TEXT,attempts INTEGER)')
            db.execute('INSERT INTO identity VALUES (?)', (json.dumps(original),))
            db.execute('INSERT INTO questions VALUES (?,?,?,?,?)',
                       (key, json.dumps(question), 'completed', json.dumps(dict(status='completed', id='q1')), 1))
        db.close()
        current = dict(original, code_sha256={'report.py': 'new'}, teacher={'temperature': .8},
                       api_history_version=tc.API_HISTORY_VERSION)
        store = tc.CollectionStore(filename, current)
        self.addCleanup(store.close)
        self.assertEqual(store.count(), 1)
        self.assertFalse(store.candidates(True))
        self.assertEqual(set(store.changed_fields), {'code_sha256', 'teacher', 'api_history_version'})
        self.assertEqual(len(store.history()), 2)
        self.assertEqual(store.db.execute('SELECT count(*) FROM question_attempts').fetchone()[0], 1)
        self.assertFalse(store.claim(key))
        for changed in (dict(current, system='other'),
                        dict(current, benchmark_manifest=dict(corpus_sha256='different'))):
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                tc.CollectionStore(filename, changed)

    def test_judgments_protect_correct_and_allow_only_rejected_questions_to_retry(self):
        row, _, _ = self.sample()
        store = tc.CollectionStore(self.directory / 'state.sqlite', dict(source=SOURCE, mode='official'))
        self.addCleanup(store.close)
        rows = [dict(row, id=str(i), question=f'Question {i}?', query=f'Question {i}?', collection_attempt=1,
                     question_id=question_key(f'Question {i}?')) for i in range(3)]
        store.add([dict(id=r['id'], query=r['question'], answer=r['answer']) for r in rows])
        for result in rows:
            key = result['question_id']
            store.claim(key)
            store.finish(key, result)
        folder = self.directory / 'judgments' / 'old'
        folder.mkdir(parents=True)
        judged = [dict(rows[0], correctness='Correct', judge_score=1),
                  dict(rows[1], correctness='Incorrect', judge_score=0),
                  dict(rows[2], correctness=None, judge_score=None)]
        (folder / 'scored.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in judged), encoding='utf-8')
        write_json(folder / 'manifest.json', dict(source=SOURCE, complete=False,
                   collection_identity=dict(mode='official')))
        self.assertEqual(store.sync_judgments(self.directory), 2)
        self.assertEqual(store.count(), 2)  # one confirmed correct + one unjudged
        self.assertEqual(store.judgment_counts(), dict(correct=1, incorrect=1, unjudged=1))
        self.assertFalse(store.candidates(False))
        self.assertEqual([key for key, _ in store.candidates(True)], [rows[1]['question_id']])
        self.assertFalse(store.claim(rows[0]['question_id']))
        store.finish(rows[0]['question_id'], dict(status='failed'))
        self.assertEqual(store.judgment_counts()['correct'], 1)
        store.claim(rows[1]['question_id'])
        replacement = dict(rows[1], prediction='New candidate')
        store.finish(rows[1]['question_id'], replacement)
        self.assertEqual(store.sync_judgments(self.directory), 0)  # old verdict belongs to old attempt
        self.assertEqual(store.judgment_counts(), dict(correct=1, incorrect=0, unjudged=2))
        self.assertEqual(store.count(), 3)
        store.export(self.directory)
        exported = [json.loads(line) for line in (self.directory / 'trajectories.jsonl').read_text().splitlines()]
        self.assertEqual(exported[0]['judge_score'], 1)
        self.assertEqual(exported[1]['prediction'], 'New candidate')
        self.assertEqual(store.db.execute('SELECT count(*) FROM question_attempts').fetchone()[0], 4)

    def test_positive_judgment_is_not_downgraded_and_changed_judgment_file_is_rejected(self):
        row, _, _ = self.sample()
        row = dict(row, collection_attempt=1)
        store = tc.CollectionStore(self.directory / 'state.sqlite', dict(source=SOURCE, mode='official'))
        self.addCleanup(store.close)
        store.add([dict(id=row['id'], query=row['question'], answer=row['answer'])])
        store.claim(row['question_id'])
        store.finish(row['question_id'], row)
        for number, label in enumerate((1, 0)):
            folder = self.directory / 'judgments' / str(number)
            folder.mkdir(parents=True)
            source = folder / 'scored.jsonl'
            source.write_text(json.dumps(dict(row, judge_score=label,
                              correctness='Correct' if label else 'Incorrect')) + '\n', encoding='utf-8')
            write_json(folder / 'manifest.json', dict(source=SOURCE, collection_identity=dict(mode='official'),
                                                     scored_sha256=digest(source)))
        store.sync_judgments(self.directory)
        self.assertEqual(store.judgment_counts()['correct'], 1)
        self.assertFalse(store.candidates(True))
        source.write_text('{}\n')
        with self.assertRaisesRegex(ValueError, 'judgment file changed'):
            store.sync_judgments(self.directory)

    def test_exclusive_lock_does_not_remove_another_owners_lock(self):
        with tc.collection_lock(self.directory):
            with self.assertRaises(FileExistsError):
                with tc.collection_lock(self.directory):
                    pass
            self.assertTrue((self.directory / 'collection.lock').exists())
        # The file remains, but ownership ends when the descriptor is closed.
        with tc.collection_lock(self.directory):
            pass

    def test_hard_exit_preserves_jsonl_and_resumes_only_unfinished_questions(self):
        script = '''
import os
import sys
from pathlib import Path
from search_comp.experiments.collection_store import CollectionStore, collection_lock
from search_comp.data.openseeker import question_key
directory = Path(sys.argv[1])
with collection_lock(directory):
    store = CollectionStore(directory / 'state.sqlite', dict(mode='official'))
    store.add([dict(id=str(i), query=f'Question {i}?', answer='Paris') for i in range(3)])
    for i in range(2):
        key = question_key(f'Question {i}?')
        store.claim(key)
        store.finish(key, dict(status='completed', id=str(i)), directory=directory)
    store.claim(question_key('Question 2?'))
    os._exit(0)
'''
        subprocess.run([sys.executable, '-c', script, str(self.directory)],
                       check=True, timeout=30, cwd=ROOT)
        filename = self.directory / 'trajectories.jsonl'
        self.assertEqual([json.loads(line)['id'] for line in filename.read_text().splitlines()], ['0', '1'])
        # Simulate termination in the middle of appending the next record.
        with filename.open('ab') as stream:
            stream.write(b'{"status":')
        with tc.collection_lock(self.directory):
            store = tc.CollectionStore(self.directory / 'state.sqlite', dict(mode='official'))
            try:
                self.assertEqual(store.count(), 2)
                self.assertEqual([key for key, _ in store.candidates(False)], [question_key('Question 2?')])
                store.export(self.directory)
                self.assertEqual([json.loads(line)['id'] for line in filename.read_text().splitlines()], ['0', '1'])
                key = question_key('Question 2?')
                store.claim(key)
                # Simulate a crash between the SQLite commit and JSONL append.
                store.finish(key, dict(status='completed', id='2'))
                store.export(self.directory)
                self.assertEqual([json.loads(line)['id'] for line in filename.read_text().splitlines()], ['0', '1', '2'])
                self.assertFalse(store.candidates(False))
            finally:
                store.close()

    def test_teacher_body_and_bounded_retry(self):
        client = tc.TeacherClient('https://api.deepseek.com', 'deepseek-flash', 'secret',
            thinking='enabled', effort='max', temperature=0.3, top_p=1., max_tokens=20, timeout=1, attempts=2)
        self.addCleanup(client.close)
        reply = tc.httpx.Response(200, json=response('Paris'))
        with patch.object(client.http, 'post', return_value=reply) as send:
            client([dict(role='user', content='Question')], 15)
        body = json.loads(send.call_args.kwargs['content'])
        self.assertEqual(body['max_tokens'], 15)
        self.assertEqual(body['reasoning_effort'], 'max')
        self.assertEqual(body['thinking'], dict(type='enabled'))
        self.assertNotIn('secret', json.dumps(body))
        with patch.object(client.http, 'post', return_value=tc.httpx.Response(401)) as send:
            with self.assertRaisesRegex(ValueError, '^teacher_http_401$'):
                client([], 15)
        self.assertEqual(send.call_count, 1)

        with patch.object(client.http, 'post', side_effect=[
                tc.httpx.Response(503), reply]) as send, \
                patch.object(tc.time, 'sleep'):
            client([dict(role='user', content='unchanged prefix')], 15)
        self.assertEqual(send.call_count, 2)
        self.assertEqual(send.call_args_list[0].kwargs['content'], send.call_args_list[1].kwargs['content'])

        with patch.object(client.http, 'post', side_effect=tc.httpx.ReadTimeout('secret')) as send, \
                patch.object(tc.time, 'sleep'):
            with self.assertRaisesRegex(ValueError, '^teacher_transport_error$'):
                client([], 15)
        self.assertEqual(send.call_count, 2)

    def test_only_judge_positive_rows_are_accepted_for_training(self):
        row, _, _ = self.sample()
        with self.assertRaises(ValueError):
            normalize_collected(row)
        row['correctness'] = 'Correct'
        row['judge_score'] = 1
        self.assertEqual(normalize_collected(row)['messages'], row['messages'])
        row['source'] = 'browsecomp-sft'
        with self.assertRaises(ValueError):
            normalize_collected(row)

    def test_parallel_judge_keeps_em_f1_and_exports_only_positive(self):
        row, _, _ = self.sample()
        rows = [dict(row, id=str(i), question_id=str(i), prediction=p)
                for i, p in enumerate(('Paris', 'Tokyo', 'unknown'))]
        (self.directory / 'trajectories.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        write_json(self.directory / 'collection.json', dict(source=SOURCE, mode='official'))

        def judge(messages, endpoint=0):
            payload = json.loads(messages[0]['content'].split('\n', 1)[1])
            value = payload['candidate_answer']
            if value == 'unknown':
                return 'ambiguous'
            return 'A' if value == 'Paris' else 'B'

        client = Mock(urls=['http://127.0.0.1:8010/v1'], side_effect=judge)
        with patch.object(tc, 'configure'), patch('search_comp.evaluation.judging.ChatJudge', return_value=client):
            with self.assertRaisesRegex(ValueError, 'judge errors'):
                tc.judge_collection(collection_dir=str(self.directory), run_name='test',
                    urls='http://127.0.0.1:8010/v1', model='local', workers=3, attempts=1,
                    max_tokens=100, timeout=1, enable_thinking=False, environment={})
        output = next((self.directory / 'judgments').iterdir())
        summary = json.loads((output / 'manifest.json').read_text())
        self.assertEqual(summary['correct'], 1)
        self.assertEqual(summary['judge_errors'], 1)
        self.assertAlmostEqual(summary['em'], 1 / 3)
        self.assertAlmostEqual(summary['f1'], 1 / 3)
        verified = [json.loads(line) for line in (output / 'verified.jsonl').read_text().splitlines()]
        self.assertEqual([r['prediction'] for r in verified], ['Paris'])
        self.assertEqual(verified[0]['source'], SOURCE)
        self.assertEqual(verified[0]['judge_source_sha256'], digest(self.directory / 'trajectories.jsonl'))

    def test_launchers_are_independent_and_typed(self):
        files = sorted((ROOT / 'scripts/data/py').glob('*browsecomp_plus*.py'))
        new_files = [p for p in files if 34 <= int(p.name[:2]) <= 40]
        self.assertEqual(len(new_files), 7)
        for filename in new_files:
            settings = runpy.run_path(str(filename), run_name='inspect_parameters')
            launcher = filename.parent.parent / 'sh' / (filename.stem + '.sh')
            defaults = launcher_defaults(launcher, settings['SCHEMA'])
            self.assertIn('ENVIRONMENT', defaults)
            self.assertNotIn(b'\r', launcher.read_bytes())

    def test_parallel_collection_resume_does_not_resubmit_completed_questions(self):
        from search_comp.workflows import offline_benchmark as backend
        tokenizer = self.directory / 'tokenizer'
        tokenizer.mkdir()
        (tokenizer / 'tokenizer.json').write_text('{}')
        rows = [dict(id=str(i), query=f'Question {i}?', answer='Paris') for i in range(4)]
        requested = []
        lock = threading.Lock()
        active = peak = 0

        def teacher(messages, budget):
            nonlocal active, peak
            question = messages[1]['content']
            with lock:
                requested.append(question)
                active += 1
                peak = max(peak, active)
            time.sleep(0.02)
            with lock:
                active -= 1
            if 'Question 0?' in question and requested.count(question) == 1:
                raise ValueError('temporary_failure')
            return response('Explanation: evidence.\nExact Answer: Paris\nConfidence: 90%')

        options = dict(mode='openseeker', profile='test', benchmark_dir=str(self.directory),
            prompt_data=None, tokenizer_path=str(tokenizer), snippet_tokenizer_path=str(tokenizer),
            target_count=2, workers=2, retry_failed=False, teacher_url='https://api.deepseek.com',
            teacher_model='deepseek-flash', thinking='enabled', effort='high', temperature=1., top_p=1.,
            max_tokens=100, max_total_tokens=200, max_turns=4, max_history_chars=10000,
            timeout=1, attempts=1, topk=5, snippet_tokens=512, read_tokens=512, tool_count=4, environment={})
        teacher.options = dict(model='deepseek-flash', temperature=1., max_tokens=100)
        def tools(*args, **kwargs):
            return Mock(retrieved=set(), visited=set(), counts={}, trace=[])
        with ExitStack() as stack:
            stack.enter_context(patch.object(tc, 'configure'))
            stack.enter_context(patch.object(tc, 'ROOT', self.directory))
            stack.enter_context(patch.object(tc, 'TeacherClient', return_value=teacher))
            for name, value in dict(prepared_questions=(rows, {}), agent_prompt=('system', 'fixture'),
                                    verify_index={}, open_documents=object(), open_retrieval=object(),
                                    load_snippet_tokenizer=object()).items():
                stack.enter_context(patch.object(backend, name, return_value=value))
            stack.enter_context(patch.object(backend, 'make_local_tools', side_effect=tools))
            directory = tc.collect(**options)
            self.assertEqual(len(requested), 3)  # one failed, two complete
            self.assertGreaterEqual(peak, 2)
            known = json.loads((directory / 'trajectories.jsonl').read_text().splitlines()[0])
            folder = directory / 'judgments' / 'existing'
            folder.mkdir(parents=True)
            (folder / 'scored.jsonl').write_text(json.dumps(dict(known, correctness='Correct', judge_score=1)) + '\n', encoding='utf-8')
            write_json(folder / 'manifest.json', dict(source=SOURCE, collection_identity=dict(mode='openseeker')))
            # Unrelated source changes and revised sampling no longer discard the original queue.
            (self.directory / 'search_comp').mkdir()
            (self.directory / 'search_comp/report.py').write_text('# reporting change\n')
            teacher.options['temperature'] = .8
            options['temperature'] = .8
            options['target_count'] = 3
            tc.collect(**options)
            self.assertEqual(len(requested), 4)
            options.update(target_count=4, retry_failed=True)
            tc.collect(**options)
            self.assertEqual(len(requested), 5)
            tc.collect(**options)
            self.assertEqual(len(requested), 5)
        results = [json.loads(line) for line in (directory / 'trajectories.jsonl').read_text().splitlines()]
        self.assertEqual(len(results), 4)
        self.assertEqual(len({r['question_id'] for r in results}), 4)
        summary = json.loads((directory / 'summary.json').read_text())
        self.assertTrue(summary['target_reached'])
        self.assertEqual(summary['usage_this_run']['requests'], 0)  # last run reused all questions
        progress = json.loads((directory / 'progress.json').read_text())
        self.assertEqual(progress['status'], 'complete')
        self.assertEqual(progress['reused'], 4)
        self.assertEqual(summary['judgments']['correct'], 1)
        self.assertEqual(len(json.loads((directory / 'identity_history.json').read_text())), 2)

    def test_whole_question_retries_are_bounded_and_stop_after_success(self):
        from search_comp.workflows import offline_benchmark as backend
        tokenizer = self.directory / 'tokenizer'
        tokenizer.mkdir()
        (tokenizer / 'tokenizer.json').write_text('{}')
        row = dict(id='q1', query='Capital?', answer='Paris')
        options = dict(mode='openseeker', profile='retry', benchmark_dir=str(self.directory), prompt_data=None,
            tokenizer_path=str(tokenizer), snippet_tokenizer_path=str(tokenizer), target_count=1, workers=2,
            retry_failed=True, teacher_url='https://api.deepseek.com', teacher_model='deepseek-flash',
            thinking='enabled', effort='high', temperature=1., top_p=1., max_tokens=100, max_total_tokens=200,
            max_turns=4, max_history_chars=10000, timeout=1, attempts=1, topk=5, snippet_tokens=512,
            read_tokens=512, tool_count=4, environment={})
        with ExitStack() as stack:
            stack.enter_context(patch.object(tc, 'configure'))
            stack.enter_context(patch.object(tc, 'ROOT', self.directory))
            client = stack.enter_context(patch.object(tc, 'TeacherClient'))
            for name, value in dict(prepared_questions=([row], {}), agent_prompt=('system', 'fixture'),
                                    verify_index={}, open_documents=object(), open_retrieval=object(),
                                    load_snippet_tokenizer=object()).items():
                stack.enter_context(patch.object(backend, name, return_value=value))
            stack.enter_context(patch.object(backend, 'make_local_tools',
                side_effect=lambda *a, **k: Mock(retrieved=set(), visited=set(), counts={}, trace=[])))
            for index, (enabled, retries, failures, expected) in enumerate(
                    ((True, 2, 9, 3), (False, 2, 9, 1), (True, 2, 2, 3), (True, 0, 9, 1))):
                calls = []

                def teacher(messages, budget):
                    calls.append(json.loads(json.dumps(messages)))
                    if len(calls) <= failures:
                        raise ValueError('temporary_failure')
                    return response('Explanation: evidence.\nExact Answer: Paris\nConfidence: 99%')

                teacher.options = dict(model='deepseek-flash')
                client.return_value = teacher
                options.update(profile=f'retry_{index}', retry_failed=enabled, question_retries=retries)
                if failures >= expected:
                    with self.assertRaisesRegex(ValueError, 'target not reached'):
                        tc.collect(**options)
                else:
                    tc.collect(**options)
                self.assertEqual(len(calls), expected)
                self.assertTrue(all(len(messages) == 2 for messages in calls))
                directory = self.directory / 'artifacts/datasets' / SOURCE / 'collections/openseeker' / options['profile']
                summary = json.loads((directory / 'summary.json').read_text())
                self.assertEqual(summary['attempts_this_run'], expected)
                self.assertEqual(summary['retries_this_run'], expected - 1)
                with sqlite3.connect(directory / 'state.sqlite') as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM question_attempts').fetchone()[0], expected)
                db.close()
                if failures < expected:
                    tc.collect(**options)
                    self.assertEqual(len(calls), expected)
            for invalid in (-1, 1.5, True):
                with self.assertRaisesRegex(ValueError, 'QUESTION_RETRIES'):
                    tc.collect(**dict(options, question_retries=invalid))

    def test_prepare_rejects_unknown_or_modified_judgment_exports(self):
        from search_comp.experiments import data as datasets
        source = self.directory / 'verified.jsonl'
        row, _, _ = self.sample()
        row.update(correctness='Correct', judge_score=1)
        source.write_text(json.dumps(row) + '\n', encoding='utf-8')
        evidence = dict(source=SOURCE, complete=False, verified_sha256=digest(source),
                        collection_identity=dict(mode='official'))
        write_json(self.directory / 'manifest.json', evidence)
        options = dict(dataset_name=SOURCE, source=SOURCE, snapshot_dir=None, inputs=[str(source)],
                       profile='prepared', models=['local'], max_length=100, min_length=1,
                       correctness='Correct', observations='any', workers=1, seed=42,
                       val_fraction=0, test_fraction=0, offline=True, environment={})
        with patch.object(datasets, 'configure'), patch.object(datasets, 'ROOT', self.directory), \
                patch('search_comp.workflows.prepare_openseeker.run') as prepare:
            with self.assertRaisesRegex(ValueError, 'verified.jsonl'):
                datasets.prepare_dataset(**options)
            evidence['complete'] = True
            write_json(self.directory / 'manifest.json', evidence)
            source.write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'verified.jsonl'):
                datasets.prepare_dataset(**options)
            self.assertFalse(prepare.called)

    def test_collected_evaluation_preserves_matching_read_mode(self):
        from search_comp.experiments import benchmarks
        spec = dict(dataset_manifest=dict(arguments=dict(source=SOURCE), prompt_modes={'official': 1}))
        write_json(self.directory / 'experiment.json', spec)
        options = dict(method='plain', benchmark='browsecomp-plus', benchmark_dir='unused',
            training_run=str(self.directory), model_path=None, prompt_data=None, run_name='test',
            generation=dict(prompt_profile='official', allow_visit=False), environment={})
        with patch.object(benchmarks, 'configure'), patch.object(benchmarks, 'resolve_target',
                return_value=(SOURCE, self.directory, 'model', 'plain', 'checkpoint')):
            options['generation']['prompt_profile'] = 'original'
            with self.assertRaisesRegex(ValueError, 'capabilities must match'):
                benchmarks.evaluate(**options, overlap='filter')


if __name__ == '__main__':
    unittest.main()
