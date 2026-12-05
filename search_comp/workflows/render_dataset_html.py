#!/usr/bin/env python3
"""Render dataset JSONL files or prepared dataset directories as offline HTML."""
import json
import re
from pathlib import Path


DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / 'scripts' / 'templates' / '40_dataset.html'
OBSERVATION = re.compile(r'<(tool_response|information)>(.*?)</\1>', re.S)
SPLIT_GROUPS = (('train', 'validation', 'test'), ('trajectories', 'failures'),
                ('scored', 'verified'), ('normalized',), ('rejected',))
SPLITS = {'auto', 'all', *(name for group in SPLIT_GROUPS for name in group)}
METADATA_FILES = ('manifest.json', 'collection.json', 'summary.json', 'progress.json')
ERROR_TYPES = {
    'answer': '最终答案错误',
    'parse': '解析／输出格式错误',
    'tool_call': '工具调用／参数错误',
    'tool_execution': '工具执行错误',
    'budget': '预算／恢复次数耗尽',
    'generation': '生成不完整／响应异常',
    'transport': 'API／网络错误',
    'collection': '采集失败',
    'judge': '判分失败／未知',
}
PARSE_ERRORS = {
    'invalid_tool_call', 'mixed_tool_protocol', 'assistant_tool_result',
    'expected_text_tool_protocol', 'unsupported_tool_protocol',
    'invalid_browser_calls', 'invalid_browser_arguments', 'expected_native_browser_calls',
    'invalid_official_native_message', 'invalid_official_native_calls',
    'invalid_official_native_call', 'invalid_official_native_arguments', 'expected_native_official_calls',
    'missing_official_answer_fields', 'empty_final_answer', 'incomplete final answer',
}
TOOL_CALL_ERRORS = {
    'invalid_tool_call', 'mixed_tool_protocol', 'assistant_tool_result', 'unknown_tool',
    'invalid_tool_arguments', 'official_requires_one_call', 'expected_text_tool_protocol',
    'invalid_browser_calls', 'invalid_browser_arguments', 'unknown_browser_tool',
    'expected_native_browser_calls', 'duplicate_browser_call_id',
    'invalid_official_native_calls', 'invalid_official_native_call',
    'invalid_official_native_arguments', 'expected_native_official_calls', 'duplicate_official_call_id',
}
BUDGET_ERRORS = {'turn_limit', 'tool_budget', 'generation_token_limit', 'history_character_limit',
                 'tool_call_recovery_limit'}
GENERATION_ERRORS = {'incomplete_generation', 'invalid_token_usage', 'invalid_official_finish_reason'}
# These prefixes are emitted by NativeBrowser, not inferred from arbitrary "error" text.
BROWSER_ERROR = re.compile(r'^Error (executing|rendering) (browser\.(?:search|open|find)):')


def classify_errors(row, messages):
    """Describe recorded errors without judging reasoning or counting earlier attempts."""
    events = []

    def add(kind, code, location, **details):
        events.append(dict(type=kind, code=str(code), location=location, **details))

    def classify(code, location, **details):
        if code in PARSE_ERRORS:
            add('parse', code, location, **details)
        if code in TOOL_CALL_ERRORS:
            add('tool_call', code, location, **details)
        if code in BUDGET_ERRORS:
            add('budget', code, location, **details)
        if code in GENERATION_ERRORS:
            add('generation', code, location, **details)
        if code == 'teacher_transport_error' or re.fullmatch(r'teacher_http_\d+', code):
            add('transport', code, location, **details)

    if row.get('correctness') == 'Incorrect' or row.get('judge_score') == 0:
        add('answer', 'Incorrect', '最终答案判定')
    if (('judge_score' in row and row['judge_score'] is None)
            or row.get('judge_error') or row.get('score_source') == 'judge_error'):
        add('judge', row.get('judge_error') or 'judge_unknown', '答案判分')
    code = row.get('error')
    code = code if isinstance(code, str) else None
    if code:
        classify(code, '采集结果')
    if row.get('error_type') == 'JSONDecodeError' and code not in PARSE_ERRORS:
        add('parse', code or 'JSONDecodeError', '采集结果', error_type='JSONDecodeError')
    if row.get('status') == 'failed':
        add('collection', code or row.get('error_type') or 'collection_failed', '采集结果',
            error_type=row.get('error_type'))

    for index, message in enumerate(messages):
        feedback = message.get('tool_call_error')
        if not isinstance(feedback, dict):
            continue
        code = str(feedback.get('code') or 'tool_call_error')
        details = dict(message=index)
        assistant_index = feedback.get('assistant_index')
        if type(assistant_index) is int and 0 <= assistant_index < len(messages):
            details['assistant_message'] = assistant_index
        add('tool_call', code, f'消息 #{index + 1}（调用错误反馈）', **details)
        if code in PARSE_ERRORS:
            add('parse', code, f'消息 #{index + 1}（调用错误反馈）', **details)

    counts = row.get('tool_error_counts')
    if isinstance(counts, dict):
        for code, count in counts.items():
            if type(count) is int and count > 0 and not any(
                    e['type'] == 'tool_call' and e['code'] == code for e in events):
                add('tool_call', code, f'工具错误汇总（{count} 次）')
                if code in PARSE_ERRORS:
                    add('parse', code, f'工具错误汇总（{count} 次）')
    recovered = row.get('recovered_tool_errors')
    if (type(recovered) is int and recovered > 0
            and not any(e['type'] == 'tool_call' for e in events)):
        add('tool_call', 'recovered_tool_errors', f'工具错误汇总（{recovered} 次）')

    # Failed native archives may only retain tool results in api_messages.
    api_messages = row.get('api_messages')
    api_messages = api_messages if isinstance(api_messages, list) else []
    shown_tools = {m.get('content') for m in messages
                   if m.get('role') in ('tool', 'tool_output') and isinstance(m.get('content'), str)}
    for source, history in (('消息', messages), ('API 消息', api_messages)):
        for index, message in enumerate(history):
            if not isinstance(message, dict) or message.get('role') not in ('tool', 'tool_output'):
                continue
            content = message.get('content')
            if not isinstance(content, str) or (source == 'API 消息' and content in shown_tools):
                continue
            match = BROWSER_ERROR.match(content.strip())
            if match:
                details = dict(message=index) if source == '消息' else dict(api_message=index)
                add('tool_execution', f'browser_{match[1]}_error', f'{source} #{index + 1}',
                    detail=content, **details)
    return dict(error_types=[kind for kind in ERROR_TYPES if any(e['type'] == kind for e in events)],
                errors=events)


def resolve_sources(source, split='auto'):
    """Resolve one data stage; never double-count scored and verified exports."""
    source = Path(source)
    if split not in SPLITS:
        raise ValueError(f'unsupported split {split!r}; choose from {", ".join(sorted(SPLITS))}')
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f'dataset directory or JSONL file does not exist: {source}')
    if split in {'auto', 'all'}:
        group = next((group for group in SPLIT_GROUPS if any((source / f'{name}.jsonl').is_file()
                                                            for name in group)), None)
        if group is None:
            raise ValueError(f'{source}: no supported dataset JSONL files; select a prepared, collection or judgment directory')
        # verified is a subset of scored; normalized/rejected are not extra splits.
        names = group if split == 'all' and group != ('scored', 'verified') else group[:1]
        sources = [source / f'{name}.jsonl' for name in names if (source / f'{name}.jsonl').is_file()]
        if not sources:
            sources = [source / f'{name}.jsonl' for name in group if (source / f'{name}.jsonl').is_file()][:1]
        return sources
    filename = source / f'{split}.jsonl'
    if not filename.is_file():
        raise FileNotFoundError(f'{filename}: split is absent; use SPLIT=auto or select an existing JSONL')
    return [filename]


def prepare_record(row, source, line_number):
    messages = row.get('messages', row.get('trajectory', []))
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError('messages/trajectory must be a list of objects')
    observations = []
    seen_assistant = False
    for index, message in enumerate(messages):
        role = message.get('role')
        content = message.get('content') or ''
        if not isinstance(content, str):
            continue  # Non-text content is preserved in the raw message view.
        if role in ('tool', 'tool_output') and content:
            observations.append(dict(message=index, kind='raw_tool', text=content))
        elif role == 'user':
            for match in OBSERVATION.finditer(content):
                # Match the prepared OpenSeeker / Search-R1 role boundaries;
                # do not count protocol examples quoted in system/assistant text.
                eligible = (index > 1 if match[1] == 'tool_response' else
                            seen_assistant and match.group(0).strip() == content.strip())
                if eligible and match[2]:
                    observations.append(dict(message=index, kind=match[1], text=match[2]))
        if role in ('assistant', 'reasoning', 'tool_call', 'answer'):
            seen_assistant = True
    question = row.get('question') or row.get('query') or next(
        (m.get('content', '') for m in messages if m.get('role') == 'user'), '')
    return dict(
        id=row.get('id', f'{source.name}:{line_number}'), source=str(source), line=line_number,
        question=question, messages=messages, observations=observations,
        observation_chars=sum(len(o['text']) for o in observations), raw=row,
        **classify_errors(row, messages),
    )


def render_report(source, destination, *, split='auto', limit=0, offset=0,
                  template=DEFAULT_TEMPLATE, title='数据集轨迹浏览器'):
    source, destination, template = Path(source), Path(destination), Path(template)
    if limit < -1 or offset < 0:
        raise ValueError('limit must be -1, 0 or positive; offset must be nonnegative')
    limit = max(0, limit)
    sources = resolve_sources(source, split)
    folder = source if source.is_dir() else source.parent
    protected = {p.resolve() for p in sources} | {template.resolve()}
    protected |= {(folder / name).resolve() for name in (*METADATA_FILES, 'state.sqlite')}
    if source.is_dir():
        protected |= {p.resolve() for p in source.iterdir() if p.is_file()}
    if destination.resolve() in protected:
        raise ValueError('output must not overwrite a dataset file or template')
    records, scanned = [], 0
    for path in sources:
        with path.open(encoding='utf-8-sig') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                if scanned < offset:
                    scanned += 1
                    continue
                if limit and len(records) >= limit:
                    break
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('expected a JSON object')
                    record = prepare_record(row, path, line_number)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                records.append(record)
        if limit and len(records) >= limit:
            break
    metadata = {name: json.loads((folder / name).read_text(encoding='utf-8'))
                for name in METADATA_FILES
                if (folder / name).is_file()}
    manifest = metadata.get('manifest.json', metadata.get('collection.json'))
    payload = json.dumps(dict(title=title, source=str(source), split=split if source.is_dir() else None,
                              offset=offset, limit=limit, records=records, manifest=manifest,
                              sources=[str(path) for path in sources], metadata=metadata,
                              error_type_labels=ERROR_TYPES),
                         ensure_ascii=False, allow_nan=False)
    payload = payload.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    markup = template.read_text(encoding='utf-8')
    if markup.count('__DATASET_DATA__') != 1:
        raise ValueError('template must contain exactly one __DATASET_DATA__ marker')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markup.replace('__DATASET_DATA__', payload), encoding='utf-8')
    return len(records)
