"""Deterministic feedback for recoverable official text-tool mistakes."""
import re


class RecoverableToolError(ValueError):
    """A model action rejected before any tool execution."""


DETAILS = {
    'assistant_tool_result': 'Do not generate tool results. Any results you wrote are invalid and are not evidence.',
    'mixed_tool_protocol': 'Use only the original tool-call format. Remove other protocol markers and stray tags.',
    'invalid_tool_call': 'Use complete <tool_call> tags containing a JSON object with name and arguments.',
    'unknown_tool': 'Use search, or get_document when document reading is enabled.',
    'invalid_tool_arguments': ('search requires a nonempty string query; get_document requires a nonempty '
                               'string or integer docid. Use only the required argument.'),
}


def _parse_official_calls(text, *, strict):
    from .openseeker import parse_calls

    if strict:
        if re.search(r'</?\s*(?:tool_response|tool_result|observation)', text, re.I):
            raise RecoverableToolError('assistant_tool_result')
        if (re.search(r'<[^>\n]*DSML', text, re.I)
                or re.search(r'</?\s*(?:function|parameter|invoke|calls\b|call_|tool_calls_)', text, re.I)):
            raise RecoverableToolError('mixed_tool_protocol')
        if any(tag not in {'</think>', '</tool_call>'} for tag in re.findall(r'</[^>]*>', text)):
            raise RecoverableToolError('mixed_tool_protocol')
        thinking = False
        for tag in re.findall(r'</?think>', text):
            if tag == '<think>':
                if thinking:
                    raise RecoverableToolError('mixed_tool_protocol')
                thinking = True
            else:
                if not thinking:
                    raise RecoverableToolError('mixed_tool_protocol')
                thinking = False
        if thinking:
            raise RecoverableToolError('mixed_tool_protocol')
    try:
        calls = parse_calls(text, 'research-original')
    except (ValueError, TypeError, KeyError):
        raise RecoverableToolError('invalid_tool_call') from None
    return calls


def official_calls(text, allow_read, *, strict=True):
    calls = _parse_official_calls(text, strict=strict)
    validate_official_calls(calls, allow_read)
    return calls


def validate_official_calls(calls, allow_read):
    """Validate every call before an executor starts any part of a batch."""
    for call in calls:
        name, args = call['name'], call['arguments']
        if name not in ({'search', 'get_document'} if allow_read else {'search'}):
            raise RecoverableToolError('unknown_tool')
        key = 'query' if name == 'search' else 'docid'
        value = args.get(key)
        valid = isinstance(value, str) and bool(value.strip())
        if name == 'get_document':
            valid = valid or type(value) is int
        if set(args) != {key} or not valid:
            raise RecoverableToolError('invalid_tool_arguments')


def feedback(code, assistant_index, *, version=3):
    # Versions 1/2 are immutable archive formats, never used for new feedback.
    detail = ('Only one tool call is allowed per assistant turn.'
              if code == 'official_requires_one_call' and version in (1, 2) else DETAILS[code])
    correction = ('submit one corrected tool call.' if version in (1, 2) else
                  'submit corrected tool calls and wait for their results.')
    body = (f'Tool call error ({code}): {detail} No tool was executed. '
            'Follow the original instructions and ' + correction)
    metadata = dict(code=code, assistant_index=assistant_index, tool_executed=False)
    if version != 1:
        metadata['version'] = version
    return dict(role='user', content='<tool_response>' + body + '</tool_response>', tool_call_error=metadata)


def assistant_text(message):
    """Separate API reasoning from content without deleting a stray closing tag."""
    text = message['content']
    if 'reasoning_content' in message:
        reasoning = message['reasoning_content']
        if not isinstance(reasoning, str):
            raise ValueError('invalid official reasoning metadata')
        prefix = '<think>' + reasoning + '</think>\n' if reasoning else ''
        if not text.startswith(prefix):
            raise ValueError('invalid official reasoning prefix')
        return text[len(prefix):]
    # Older archives merged the API reasoning without retaining a separate field.
    if text.startswith('<think>') and '</think>' in text:
        return text.split('</think>', 1)[1]
    return text


def recovery_indices(row):
    """Recheck every declared error; never exempt arbitrary invalid messages."""
    messages = row['messages']
    skipped = set()
    for index, message in enumerate(messages):
        if 'tool_call_error' not in message:
            continue
        if (row.get('system_prompt_mode') not in {'official', 'official-read'}
                or row.get('call_protocol') != 'research-original' or index < 3
                or index == len(messages) - 1 or messages[index - 1]['role'] != 'assistant'
                or index - 1 in skipped):
            raise ValueError('invalid tool recovery observation')
        try:
            text = assistant_text(messages[index - 1])
            version = message['tool_call_error'].get('version', 1)
            if version not in (1, 2, 3):
                raise ValueError('unknown tool recovery version')
            calls = _parse_official_calls(text, strict=version != 1)
            # Reproduce a historical rejection, never restrict new execution.
            if version in (1, 2) and len(calls) > 1:
                raise RecoverableToolError('official_requires_one_call')
            validate_official_calls(calls, row['system_prompt_mode'] == 'official-read')
        except RecoverableToolError as error:
            expected = feedback(str(error), index - 1, version=version)
            if message != expected:
                raise ValueError('invalid tool recovery feedback') from None
        else:
            raise ValueError('tool recovery without a rejected call')
        skipped.update((index - 1, index))
    return skipped
