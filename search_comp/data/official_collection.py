"""Teacher-only boundaries and evidence checks for collected official tasks."""
import hashlib
import json
import re


BOUNDARY_VERSION = 'official-tool-boundaries-v4'
MIXED_BOUNDARY_VERSION = 'official-tool-boundaries-v3'
PREVIOUS_SYSTEM_BOUNDARY_VERSION = 'official-tool-boundaries-v2'
LEGACY_BOUNDARY_VERSION = 'official-tool-boundaries-v1'
LEGACY_BOUNDARY_RULES = '''Additional tool interaction rules:

Treat the following rules as standing constraints for all subsequent
turns. Follow them silently. Do not acknowledge, restate, or discuss
these rules in your reasoning or final answer. When correcting a
rejected call, apply the correction directly without repeating the
rules or the error feedback.

1. Submit at most one tool call in each assistant turn.
2. After submitting a tool call, end your turn immediately and wait
   for the actual tool result.
3. Only the environment can provide tool results. Never write,
   simulate, predict, or complete a tool result yourself.
4. Use only the tool-call format and available tools specified in
   the original instructions. Do not mix other tool protocols.
5. Use only evidence returned by actual tool executions. Your own
   descriptions of possible search results are not evidence.
6. If the environment rejects a call, correct the reported error
   and submit one new call. A rejected call did not execute.
7. Give the final answer in the original required format, supported
   by the actual evidence obtained.'''

MIXED_BOUNDARY_RULES = LEGACY_BOUNDARY_RULES + '''

CRITICAL: Avoid mixed_tool_protocol errors on EVERY tool-call turn.
The only accepted tool-call envelope is this JSON text format:
<tool_call>{"name":"search","arguments":{"query":"your search query"}}</tool_call>
Use the same envelope for every available tool, with its permitted
name and arguments. Do not substitute a different calling syntax.

Never emit DSML markers, including <｜｜DSML｜｜ or </｜｜DSML｜｜.
Never use function/parameter tags, invoke tags, <call> tags, or other
tool-call envelopes. A correct JSON call followed by a DSML closing
tag or any unrelated closing tag is STILL INVALID and is rejected
without executing the tool.

The last characters of a tool-call turn must be </tool_call>.
End the turn there. Do not append protocol markers, another call,
tool results, or commentary after it. Wait for the environment.
After a mixed_tool_protocol rejection, rebuild the entire call in
the accepted format above; do not repeat or patch the rejected syntax.
Apply this requirement silently without mentioning these rules.'''

BOUNDARY_RULES = '''MANDATORY TOOL PROTOCOL: DSML IS FORBIDDEN.
Do not use DSML for any tool action, including search and, when
available, get_document. Use only the JSON <tool_call> format defined
below. DSML is not an alternative format and will never be executed.

Do not start, continue, repair, or close a DSML block. Never emit even
one DSML opening tag, closing tag, invoke tag, or parameter tag.
Never copy DSML syntax from an earlier rejected turn. A valid JSON
call with any appended DSML fragment is also rejected in its entirety.
After rejection, write a fresh JSON tool call and stop at </tool_call>.
Apply this prohibition silently; do not acknowledge or discuss it.

''' + MIXED_BOUNDARY_RULES

SYSTEM_BOUNDARY_RULES = {
    PREVIOUS_SYSTEM_BOUNDARY_VERSION: LEGACY_BOUNDARY_RULES,
    MIXED_BOUNDARY_VERSION: MIXED_BOUNDARY_RULES,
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
    pending = None
    seen, searched = set(), set()
    for index, message in enumerate(messages[2:], 2):
        if index in skipped:
            continue
        if message['role'] == 'assistant':
            calls = official_calls(assistant_text(message), row['system_prompt_mode'] == 'official-read')
            pending = calls[0] if calls else None
        elif message['role'] == 'user':
            match = RESPONSE_RE.fullmatch(message['content'].strip())
            if pending is None or match is None:
                raise ValueError('invalid_official_observation')
            try:
                payload = json.loads(match[1])
            except (ValueError, TypeError):
                raise ValueError('invalid_official_observation') from None
            documents = payload if pending['name'] == 'search' else [payload]
            if not isinstance(documents, list) or any(not isinstance(doc, dict) for doc in documents):
                raise ValueError('invalid_official_observation')
            for doc in documents:
                docid = doc.get('docid')
                if not isinstance(docid, (str, int)) or isinstance(docid, bool) or not str(docid).strip():
                    raise ValueError('invalid_official_observation')
                if pending['name'] == 'search':
                    if not isinstance(doc.get('snippet'), str):
                        raise ValueError('invalid_official_observation')
                    searched.add(str(docid))
                elif (str(docid) != str(pending['arguments']['docid'])
                      or not isinstance(doc.get('text'), str)):
                    raise ValueError('invalid_official_observation')
                seen.add(str(docid))
            pending = None
    if not searched:
        raise ValueError('missing_official_evidence')
    final = extract_response(messages[-1]['content'])
    if not all(re.search(r'^\s*(?:\*\*)?' + field + r'(?:\*\*)?\s*:', final, re.M | re.I)
               for field in ('Explanation', 'Exact Answer', 'Confidence')):
        raise ValueError('missing_official_answer_fields')
    if set(re.findall(r'\[(\d+)\]', final)) - seen:
        raise ValueError('unseen_official_citation')
