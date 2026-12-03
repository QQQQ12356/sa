"""Teacher-only boundaries and evidence checks for collected official tasks."""
import hashlib
import json
import re
from collections import deque

from .official_legacy import LEGACY_BOUNDARY_RULES, MIXED_BOUNDARY_RULES, PREVIOUS_BOUNDARY_RULES


BOUNDARY_VERSION = 'official-tool-boundaries-v5'
PREVIOUS_BOUNDARY_VERSION = 'official-tool-boundaries-v4'
MIXED_BOUNDARY_VERSION = 'official-tool-boundaries-v3'
PREVIOUS_SYSTEM_BOUNDARY_VERSION = 'official-tool-boundaries-v2'
LEGACY_BOUNDARY_VERSION = 'official-tool-boundaries-v1'
BOUNDARY_RULES = '''Tool interaction rules:
- Use only the declared tools and the JSON <tool_call> format below.
  <tool_call>{"name":"search","arguments":{"query":"your query"}}</tool_call>
- You may submit multiple independent calls in one assistant turn. Emit one
  consecutive <tool_call>...</tool_call> block per call and end the turn after
  the last block. Wait for all actual results before continuing. Calls that
  depend on new results belong in the next turn.
- Never emit DSML, function/parameter tags, or any other tool-call envelope.
  A malformed call rejects the whole batch before any tool executes.
- Only the environment supplies tool results. Never generate, simulate or
  predict observations. Use actual returned evidence, not imagined results.
- After a rejected batch, correct its calls directly without discussing these
  rules. A rejected call did not execute. Follow the requested final format.'''

SYSTEM_BOUNDARY_RULES = {
    PREVIOUS_SYSTEM_BOUNDARY_VERSION: LEGACY_BOUNDARY_RULES,
    MIXED_BOUNDARY_VERSION: MIXED_BOUNDARY_RULES,
    PREVIOUS_BOUNDARY_VERSION: PREVIOUS_BOUNDARY_RULES,
    BOUNDARY_VERSION: BOUNDARY_RULES,
}


def legacy_boundary_message():
    """The v1 user message is retained only for validating existing archives."""
    return dict(role='user', content=LEGACY_BOUNDARY_RULES)


def teacher_system_message(system, *, version=BOUNDARY_VERSION):
    try:
        rules = SYSTEM_BOUNDARY_RULES[version]
    except KeyError:
        raise ValueError('unknown_tool_boundary_rules') from None
    return dict(role='system', content=system + '\n\n' + rules)


def boundary_identity(system):
    teacher_system = teacher_system_message(system)['content']
    return dict(version=BOUNDARY_VERSION, sha256=hashlib.sha256(BOUNDARY_RULES.encode('utf-8')).hexdigest(),
                role='system', placement='system_suffix', content=BOUNDARY_RULES,
                teacher_system_sha256=hashlib.sha256(teacher_system.encode('utf-8')).hexdigest())


def validate_official_collection(row, skipped):
    """Trust only actual observation messages, never assistant-written results."""
    from .collected import SOURCE
    from .openseeker import RESPONSE_RE
    from .tool_recovery import assistant_text, official_calls
    from search_comp.evaluation.tool_agent import extract_response

    if (row.get('source') != SOURCE
            or row.get('system_prompt_mode') not in {'official', 'official-read'}):
        return
    from .official_native import from_api
    from_api(row)
    messages = row['messages']
    version = row.get('tool_boundary_rules_version')
    if version is not None:
        if version in SYSTEM_BOUNDARY_RULES:
            expected = [teacher_system_message(messages[0]['content'], version=version), messages[1]]
        elif version == LEGACY_BOUNDARY_VERSION:
            expected = [messages[0], legacy_boundary_message(), messages[1]]
        else:
            raise ValueError('unknown_tool_boundary_rules')
        if row.get('api_messages', [])[:len(expected)] != expected:
            raise ValueError('invalid_tool_boundary_prefix')
    pending = deque()
    seen, searched = set(), set()
    for index, message in enumerate(messages[2:], 2):
        if index in skipped:
            continue
        if message['role'] == 'assistant':
            if pending:
                raise ValueError('missing_official_observation')
            calls = official_calls(assistant_text(message), row['system_prompt_mode'] == 'official-read')
            pending.extend(calls)
        elif message['role'] == 'user':
            bodies = RESPONSE_RE.findall(message['content'])
            if not bodies or RESPONSE_RE.sub('', message['content']).strip():
                raise ValueError('invalid_official_observation')
            for body in bodies:
                if not pending:
                    raise ValueError('invalid_official_observation')
                call = pending.popleft()
                try:
                    payload = json.loads(body)
                except (ValueError, TypeError):
                    raise ValueError('invalid_official_observation') from None
                documents = payload if call['name'] == 'search' else [payload]
                if not isinstance(documents, list) or any(not isinstance(doc, dict) for doc in documents):
                    raise ValueError('invalid_official_observation')
                for doc in documents:
                    docid = doc.get('docid')
                    if not isinstance(docid, (str, int)) or isinstance(docid, bool) or not str(docid).strip():
                        raise ValueError('invalid_official_observation')
                    if call['name'] == 'search':
                        if not isinstance(doc.get('snippet'), str):
                            raise ValueError('invalid_official_observation')
                        searched.add(str(docid))
                    elif (str(docid) != str(call['arguments']['docid'])
                          or not isinstance(doc.get('text'), str)):
                        raise ValueError('invalid_official_observation')
                    seen.add(str(docid))
    if pending:
        raise ValueError('missing_official_observation')
    if not searched:
        raise ValueError('missing_official_evidence')
    final = extract_response(messages[-1]['content'])
    if not all(re.search(r'^\s*(?:\*\*)?' + field + r'(?:\*\*)?\s*:', final, re.M | re.I)
               for field in ('Explanation', 'Exact Answer', 'Confidence')):
        raise ValueError('missing_official_answer_fields')
    if set(re.findall(r'\[(\d+)\]', final)) - seen:
        raise ValueError('unseen_official_citation')
