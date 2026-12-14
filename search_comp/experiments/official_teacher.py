"""Collect native official tools while retaining the existing text student contract."""
import copy
import json
import re
import time

from search_comp.data.collected import SOURCE
from search_comp.data.official_native import (
    API_HISTORY_VERSION, CONVERSION_VERSION, TEACHER_PROMPT_VERSION, TEACHER_SYSTEM,
    api_tools, native_calls, student_messages,
)
from search_comp.data.qa_prompt import teacher_task_prompt
from search_comp.data.openseeker import VERSION, question_key, validate
from search_comp.offline.browsecomp_plus import extract_exact_answer
from search_comp.offline.tools import OfficialLocalTools
from .collection_progress import UsageCounter
from .teacher_history import TeacherHistory


def collect_one(row, system, args, teacher, tools, *, max_turns, max_total_tokens,
                max_history_chars, progress=None):
    allow_read = args.allow_visit
    from search_comp.data.browsecomp_plus_official import system_prompt
    if system != system_prompt(allow_read):
        raise ValueError('official_student_system_mismatch')
    profile = getattr(args, 'teacher_task_prompt', 'official')
    retriever = getattr(args, 'retriever', 'bm25')
    history = TeacherHistory([
        dict(role='system', content=TEACHER_SYSTEM),
        dict(role='user', content=teacher_task_prompt(row['query'], allow_read, profile, retriever)),
    ])
    result = dict(id=str(row['id']), benchmark_question_id=str(row['id']), source=getattr(args, 'collection_source', SOURCE),
                  protocol=VERSION, call_protocol='research-original', system_prompt_mode=args.collection_mode,
                  question=row['query'], query=row['query'], original_question=row['query'],
                  question_id=question_key(row['query']), answer=row['answer'], status='failed',
                  final_response='', prediction='', correctness=None, generated_tokens=0,
                  api_messages=history, api_responses=[], api_tools=api_tools(allow_read),
                  api_history_version=API_HISTORY_VERSION, conversion_version=CONVERSION_VERSION,
                  teacher_prompt_version=TEACHER_PROMPT_VERSION,
                  tool_executions=[], tool_timings=[], api_seconds=0.0)
    if profile != 'official':
        result.update(teacher_task_prompt=profile, teacher_retriever=retriever)
    from search_comp.data.qa_registry import QA_BENCHMARKS
    if getattr(args, 'benchmark', None) in QA_BENCHMARKS:
        result.update(upstream_dataset=args.benchmark, upstream_split='train',
                      supporting_facts=row.get('supporting_facts', []),
                      gold_docids=row.get('gold_docids', []), coverage_complete=row.get('coverage_complete', False))
        if args.benchmark == 'musique':
            result.update(hops=row['hops'], answer_aliases=row.get('answer_aliases', []))
    if row.get('answer_aliases'):
        result['answer_aliases'] = row['answer_aliases']
    if row.get('original_nq_ids'):
        result['original_nq_ids'] = row['original_nq_ids']
    usage, seen = UsageCounter(), set()

    def report(event, **fields):
        if progress:
            progress(event, **fields)

    try:
        for turn in range(1, max_turns + 1):
            remaining = max_total_tokens - result['generated_tokens']
            if remaining <= 0:
                raise ValueError('generation_token_limit')
            if history.character_count() > max_history_chars:
                raise ValueError('history_character_limit')
            report('api', turn=turn)
            started = time.perf_counter()
            try:
                response = teacher(history, remaining)
            finally:
                result['api_seconds'] += time.perf_counter() - started
            result['api_responses'].append(copy.deepcopy(response))
            usage.add(response.get('usage'))
            report('response', turn=turn, usage=response.get('usage'))
            choice = response['choices'][0]
            message = copy.deepcopy(choice['message'])
            # Preserve original content/reasoning/IDs; training serialization never enters this history.
            history.append(dict(message, role='assistant'))
            tokens = response['usage']['completion_tokens']
            if type(tokens) is not int or tokens < 0:
                raise ValueError('invalid_token_usage')
            result['generated_tokens'] += tokens
            if choice['finish_reason'] not in {'stop', 'tool_calls'}:
                raise ValueError('incomplete_generation')
            calls = native_calls(message, allow_read)
            if bool(calls) != (choice['finish_reason'] == 'tool_calls'):
                raise ValueError('invalid_official_finish_reason')
            if calls:
                if any(call['id'] in seen for call in calls):
                    raise ValueError('duplicate_official_call_id')
                seen.update(call['id'] for call in calls)
                if sum(tools.counts.values()) + len(calls) > tools.max_calls:
                    raise ValueError('tool_budget')
                report('tools', turn=turn)
                batch_before = dict(tools.timings) if isinstance(getattr(tools, 'timings', None), dict) else {}
                ordered = (tools.ordered_calls([c['function'] for c in calls])
                           if isinstance(tools, OfficialLocalTools) and tools.batch_pool is not None else None)
                for call in calls:
                    before = dict(tools.timings) if isinstance(getattr(tools, 'timings', None), dict) else {}
                    started = time.perf_counter()
                    elapsed = None
                    try:
                        prepared = next(ordered) if ordered is not None else None
                        if prepared is None:
                            observations = tools.execute([call['function']])
                        else:
                            observations, error, elapsed = prepared
                            if error is not None:
                                raise error
                    finally:
                        after = tools.timings if isinstance(getattr(tools, 'timings', None), dict) else {}
                        timing = {key: value - before.get(key, 0) for key, value in after.items()}
                        if elapsed is None:
                            elapsed = time.perf_counter() - started
                        result['tool_timings'].append(dict(tool_call_id=call['id'],
                            name=call['function']['name'], elapsed_seconds=elapsed, **timing))
                    if len(observations) != 1:
                        raise ValueError('invalid_official_tool_result')
                    wrapped = observations[0]['content']
                    match = re.fullmatch(r'<tool_response>(.*)</tool_response>', wrapped, re.S)
                    if not match:
                        raise ValueError('invalid_official_tool_result')
                    body = match[1]
                    json.loads(body)
                    result['tool_executions'].append(dict(tool_call_id=call['id'], **call['function'], result=body))
                    history.append(dict(role='tool', tool_call_id=call['id'], content=body))
                after = tools.timings if isinstance(getattr(tools, 'timings', None), dict) else {}
                report('tools_done', turn=turn,
                       timing={key: value - batch_before.get(key, 0) for key, value in after.items()})
                continue
            content = message.get('content') or ''
            if not all(re.search(r'^\s*(?:\*\*)?' + field + r'(?:\*\*)?\s*:', content, re.M | re.I)
                       for field in ('Explanation', 'Exact Answer', 'Confidence')):
                continue
            answer = extract_exact_answer(content)
            if not answer:
                raise ValueError('empty_final_answer')
            result.update(final_response=content, prediction=answer)
            result['messages'] = student_messages(result)
            validate(result)
            from search_comp.data.collected import validate_training_evidence
            validate_training_evidence(result)
            result['status'] = 'completed'
            break
        else:
            raise ValueError('turn_limit')
    except Exception as error:
        result.update(status='failed', error_type=type(error).__name__,
                      error=str(error) if type(error) is ValueError and str(error).replace('_', '').isalnum() else 'collection_error')
    result.setdefault('messages', [dict(role='system', content=system), copy.deepcopy(history[1])])
    result.update(api_messages=list(history), usage=usage.snapshot(), retrieved_docids=sorted(tools.retrieved), visited_docids=sorted(tools.visited),
                  tool_call_counts=dict(tools.counts), retrieval_trace=tools.trace)
    if isinstance(getattr(tools, 'timings', None), dict):
        result['tool_timing'] = dict(tools.timings)
    if result.get('source') != SOURCE:
        gold = set(result.get('gold_docids', []))
        result['evidence_diagnostics'] = dict(gold_documents=len(gold),
            retrieved_gold_documents=len(gold & tools.retrieved), read_gold_documents=len(gold & tools.visited),
            note='Supporting-text coverage diagnostics; not a semantic entailment judgment.')
    return result
