"""OpenSeeker wire protocol shared by preprocessing, SFT and agent inference.

Preserve original system, trajectory and answer;
render structured OpenAI calls into the same protocol.
Only observation bodies are compressible. No trajectory is silently truncated.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from .agent_prompt import render_system

CALL_RE = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.S)
RESPONSE_RE = re.compile(r'<tool_response>(.*?)</tool_response>', re.S)
CALL_BEGIN = '<tool_calls_begin>'
CALL_END = '</tool_calls_end>'
PROTOCOL = '''You may call the supplied tools. Emit one or more JSON calls as:
<tool_calls_begin>
<tool_call>{"name": "tool_name", "arguments": {}}</tool_call>
</tool_calls_end>
Tool observations arrive inside <tool_response>...</tool_response>. After reasoning,
return the final answer without further tool calls.'''
VERSION = 'openseeker-chatml-v3-original-answer'


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def parse_calls(text, protocol='openseeker'):
    """Reject incomplete or malformed action blocks instead of scoring them as answers."""
    if protocol == 'qwen-native':
        from search_comp.evaluation.qwen_native_browser import parse_assistant

        visible = text.split('</think>', 1)[-1]
        if '<｜｜DSML｜｜' in visible or '</｜｜DSML｜｜' in visible:
            raise ValueError('unsupported_tool_protocol')
        blocks = CALL_RE.findall(visible)
        if visible.count('<tool_call>') != len(blocks) or visible.count('</tool_call>') != len(blocks):
            raise ValueError('incomplete tool call')
        message = parse_assistant(visible, 1)
        return [dict(name=call['function']['name'], arguments=call['function']['arguments'])
                for call in message.get('tool_calls', [])]
    if protocol not in {'openseeker', 'research-original'}:
        raise ValueError(f'unsupported call protocol: {protocol}')
    found = CALL_RE.findall(text)
    if not found:
        if any(tag in text for tag in ('<tool_call', '</tool_call')):
            raise ValueError('incomplete tool call')
        return []
    if protocol == 'openseeker' or CALL_BEGIN in text or CALL_END in text:
        if text.count(CALL_BEGIN) != 1 or text.count(CALL_END) != 1:
            raise ValueError('missing/duplicate tool-call envelope')
        block = text.split(CALL_BEGIN, 1)[1].split(CALL_END, 1)[0]
        if CALL_RE.sub('', block).strip() or len(CALL_RE.findall(block)) != len(found):
            raise ValueError('invalid tool-call envelope')
    if text.count('<tool_call>') != len(found) or text.count('</tool_call>') != len(found):
        raise ValueError('incomplete tool call')
    calls = []
    for raw in found:
        call = json.loads(raw)
        if not isinstance(call, dict) or not isinstance(call.get('name'), str):
            raise ValueError('invalid tool name')
        args = call.get('arguments', call.get('parameters')) if protocol == 'research-original' else call.get('arguments')
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict):
            raise ValueError('tool arguments must be an object')
        calls.append(dict(name=call['name'], arguments=args))
    return calls


def message_calls(message, protocol='openseeker'):
    text = message['content']
    if protocol == 'research-original' and 'reasoning_content' in message:
        from .tool_recovery import assistant_text

        text = assistant_text(message)
    return parse_calls(text, protocol)


def question_key(question):
    return hashlib.sha256(' '.join(question.split()).casefold().encode()).hexdigest()


def normalize(row, source='unknown', index=0):
    from .qwen_native import VERSION as NATIVE_VERSION
    if row.get('protocol') == NATIVE_VERSION:
        validate(row)
        return row
    if row.get('protocol') == VERSION:
        validate(row)
        return row
    if row.get('protocol'):
        raise ValueError('unsupported OpenSeeker protocol: ' + str(row['protocol']))
    messages = copy.deepcopy(row.get('trajectory', row.get('messages')))
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or not messages:
        raise ValueError('missing messages/trajectory')
    tools = row.get('tools') or []
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list) or any(not isinstance(t, dict) for t in tools):
        raise ValueError('tools must be a list of schemas')
    out = []
    ids = {}
    pending = []
    for msg in messages:
        role = msg['role']
        content = msg.get('content') or ''
        if not isinstance(content, str):
            raise ValueError('non-text content requires an explicit multimodal adapter')
        structured = msg.get('tool_calls') or []
        if isinstance(structured, str):
            structured = json.loads(structured)
        if role == 'assistant' and structured:
            calls = []
            for c in structured:
                fn = c.get('function', c)
                args = fn.get('arguments', {})
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError('invalid structured arguments')
                calls.append(dict(name=fn['name'], arguments=args))
                if c.get('id'):
                    if c['id'] in ids:
                        raise ValueError('duplicate tool call id')
                    ids[c['id']] = fn['name']
                    pending.append(c['id'])
            reasoning = msg.get('reasoning_content') or msg.get('reasoning')
            if reasoning:
                content = '<think>\n' + reasoning + '\n</think>\n' + content
            content += '\n' + CALL_BEGIN + '\n' + '\n'.join(
                '<tool_call>' + json_text(c) + '</tool_call>' for c in calls) + '\n' + CALL_END
        elif role == 'assistant':
            reasoning = msg.get('reasoning_content') or msg.get('reasoning')
            if reasoning:
                content = '<think>\n' + reasoning + '\n</think>\n' + content
        if role == 'tool':
            cid = msg.get('tool_call_id')
            if cid:
                if cid not in pending:
                    raise ValueError('orphan/duplicate tool_call_id')
                if cid != pending[0]:
                    raise ValueError('out-of-order tool responses require explicit reordering')
                pending.remove(cid)
            elif pending:
                raise ValueError('missing tool_call_id for structured calls')
            role = 'user'
            if not RESPONSE_RE.fullmatch(content.strip()):
                content = '<tool_response>' + content + '</tool_response>'
        out.append(dict(role=role, content=content))
    if pending:
        raise ValueError('unanswered structured calls')
    if out[0]['role'] != 'system':
        out.insert(0, dict(role='system', content='You are a tool-augmented QA agent.'))
    question = row.get('question') or next((m['content'] for m in out if m['role'] == 'user'), '')
    result = dict(id=f'{source}:{index}', protocol=VERSION, messages=out, tools=tools,
                  question=question, question_id=question_key(question), answer=row.get('answer', ''),
                  source=source, source_index=index,
                  correctness=row.get('trajectory correctness'),
                  declared_tool_calls=row.get('number of tool calls', row.get('n_tool_calls')))
    if 'call_protocol' in row:
        result['call_protocol'] = row['call_protocol']
    validate(result)
    return result


def validate(row):
    from .qwen_native import VERSION as NATIVE_VERSION, validate as validate_native
    if row.get('protocol') == NATIVE_VERSION:
        return validate_native(row)
    messages = row['messages']
    call_protocol = row.get('call_protocol', 'openseeker')
    from .tool_recovery import recovery_indices
    skipped = recovery_indices(row)
    if len(messages) < 3 or [m['role'] for m in messages[:2]] != ['system', 'user']:
        raise ValueError('expected system, question, assistant trajectory')
    pending = False
    observed = False
    for index, m in enumerate(messages[2:], 2):
        if index in skipped:
            if pending and not observed:
                raise ValueError('tool call without observation before recovery')
            continue
        if m['role'] == 'assistant':
            if pending and not observed:
                raise ValueError('tool call without observation')
            pending = bool(message_calls(m, call_protocol))
            observed = False
        elif m['role'] == 'user':
            if not pending or not RESPONSE_RE.search(m['content']):
                raise ValueError('unexpected user message / orphan observation')
            if RESPONSE_RE.sub('', m['content']).strip():
                raise ValueError('text outside observation wrappers')
            observed = True
        else:
            raise ValueError('unexpected role')
    if messages[-1]['role'] != 'assistant' or message_calls(messages[-1], call_protocol):
        raise ValueError('incomplete final answer')
    if not isinstance(row.get('answer'), str) or not row['answer'].strip():
        raise ValueError('expected nonempty string reference answer')
    from .official_collection import validate_official_collection
    validate_official_collection(row, skipped)


def pieces(messages, generation_prompt=False, *, start=0, ignored=()):
    """(text, supervised, compressible) pieces; boundaries are protocol tokens."""
    for i, msg in enumerate(messages[start:], start=start):
        role, text = msg['role'], msg['content']
        supervised = role == 'assistant' and i not in ignored
        yield f'<|im_start|>{role}\n', False, False
        if role == 'user' and i > 1:
            pos = 0
            for match in RESPONSE_RE.finditer(text):
                yield text[pos:match.start(1)], False, False
                yield match.group(1), False, True
                pos = match.end(1)
            yield text[pos:], False, False
        else:
            yield text, supervised, False
        yield '<|im_end|>\n', supervised, False
    if generation_prompt:
        yield '<|im_start|>assistant\n', False, False


def encode(messages, tokenizer, generation_prompt=False, loss_segments=None,
           return_loss_segment_ids=False, tools=None, allow_invalid_calls=False, call_protocol='openseeker',
           recovery_supervision=None, system_prompt_mode=None):
    if call_protocol == 'qwen-native':
        from .qwen_native import encode as encode_native
        if generation_prompt:
            from search_comp.evaluation.qwen_native_browser import encode_prompt
            return encode_prompt(tokenizer, messages, beacon=True)
        return encode_native(messages, tokenizer, loss_segments=loss_segments,
                             return_loss_segment_ids=return_loss_segment_ids)
    ignored = set()
    if recovery_supervision is not None:
        from .trajectory_quality import SUPERVISION_VERSION
        from .tool_recovery import recovery_indices
        if recovery_supervision != SUPERVISION_VERSION:
            raise ValueError('unknown recovery supervision contract')
        # Revalidate feedback rather than trusting a caller-supplied message index.
        ignored = recovery_indices(dict(messages=messages, call_protocol=call_protocol,
                                        system_prompt_mode=system_prompt_mode))
    from ..loss_segments import (LossSegmentConfig, SEGMENT_IGNORE, SEGMENT_IDS,
                                 classify_assistant_text)
    loss = LossSegmentConfig.from_dict(loss_segments)
    segmented = return_loss_segment_ids or not loss.is_default
    ids, labels, regions = [], [], []
    segment_ids = []
    rendered = [dict(message) for message in messages]
    rendered[0]['content'] = render_system(rendered[0]['content'], tools)
    for text, supervised, compressible in pieces(rendered, generation_prompt, ignored=ignored):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if compressible and tokens:
            regions.append((len(ids), len(ids) + len(tokens)))
        ids.extend(tokens)
        labels.extend(tokens if supervised else [-100] * len(tokens))
        if segmented:
            if not supervised:
                segment_ids.extend([SEGMENT_IGNORE] * len(tokens))
            elif text == '<|im_end|>\n':
                segment_ids.extend([SEGMENT_IDS['other']] * len(tokens))
            else:
                segment_ids.extend(classify_assistant_text(text, tokenizer, expected_ids=tokens))
    n_calls = 0
    for index, message in enumerate(messages):
        if message['role'] == 'assistant' and index not in ignored:
            try:
                n_calls += len(message_calls(message, call_protocol))
            except ValueError:
                if not allow_invalid_calls:
                    raise
    return dict(input_ids=ids, labels=labels, regions=regions,
                question=messages[1]['content'], loss_segment_ids=segment_ids if segmented else None,
                n_turns=sum(m['role'] == 'assistant' for m in messages),
                n_searches=n_calls)


class OpenSeekerDataset:
    """Lazy JSONL offsets avoid holding multi-GB trajectories in RAM."""
    def __init__(self, data_path, tokenizer, max_length=16384, **kwargs):
        if kwargs.get('doc_region_split'):
            raise ValueError('OpenSeeker supports whole observations only')
        self.loss_segments = kwargs.get('loss_segments')
        self.return_loss_segment_ids = kwargs.get('return_loss_segment_ids', False)
        self.path, self.tokenizer, self.max_length = Path(data_path), tokenizer, max_length
        self.offsets = []
        with self.path.open('rb') as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError('empty dataset')

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open('rb') as f:
            f.seek(self.offsets[index])
            row = json.loads(f.readline())
        from .qwen_native import VERSION as NATIVE_VERSION, encoding_contract
        if row.get('protocol') not in {VERSION, NATIVE_VERSION}:
            raise ValueError('OpenSeeker training requires current original-answer data; '
                             'run scripts/data/sh/20_prepare_openseeker.sh 或 21_prepare_research.py using original raw/v3 data')
        row = normalize(row, index=index)
        validate(row)
        if row.get('protocol') == NATIVE_VERSION:
            if not hasattr(self, '_native_contract'):
                manifest = json.loads((self.path.parent / 'manifest.json').read_text(encoding='utf-8'))
                expected = manifest.get('native_encoding', {}).get(self.tokenizer.name_or_path)
                if expected != encoding_contract(self.tokenizer):
                    raise ValueError('native tokenizer/template/context changed; prepare a new dataset version')
                self._native_contract = expected
        if any('tool_call_error' in message for message in row['messages']):
            from .trajectory_quality import SUPERVISION_VERSION
            manifest = json.loads((self.path.parent / 'manifest.json').read_text(encoding='utf-8'))
            if (row.get('recovery_supervision') != SUPERVISION_VERSION
                    or manifest.get('error_sampling', {}).get('supervision') != SUPERVISION_VERSION):
                raise ValueError('recovery supervision differs from prepared manifest')
        sample = encode(row['messages'], self.tokenizer, loss_segments=self.loss_segments,
                        return_loss_segment_ids=self.return_loss_segment_ids, tools=row.get('tools'),
                        call_protocol=row.get('call_protocol', 'openseeker'),
                        recovery_supervision=row.get('recovery_supervision'),
                        system_prompt_mode=row.get('system_prompt_mode'))
        if len(sample['input_ids']) > self.max_length:
            raise ValueError(f"{row['id']}: exceeds max_length={self.max_length}; run prepare first")
        return sample
