"""Deterministic feedback for recoverable official text-tool mistakes."""
class RecoverableToolError(ValueError):
    """A model action rejected before any tool execution."""


DETAILS = {
    'invalid_tool_call': 'Use complete <tool_call> tags containing a JSON object with name and arguments.',
    'official_requires_one_call': 'Only one tool call is allowed per assistant turn.',
    'unknown_tool': 'Use search, or get_document when document reading is enabled.',
    'invalid_tool_arguments': ('search requires a nonempty string query; get_document requires a nonempty '
                               'string or integer docid. Use only the required argument.'),
}


def official_calls(text, allow_read):
    from .openseeker import parse_calls

    try:
        calls = parse_calls(text, 'research-original')
    except (ValueError, TypeError, KeyError):
        raise RecoverableToolError('invalid_tool_call') from None
    if len(calls) > 1:
        raise RecoverableToolError('official_requires_one_call')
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
    return calls


def feedback(code, assistant_index):
    body = (f'Tool call error ({code}): {DETAILS[code]} No tool was executed. '
            'Follow the original instructions and submit one corrected tool call.')
    return dict(role='user', content='<tool_response>' + body + '</tool_response>',
                tool_call_error=dict(code=code, assistant_index=assistant_index, tool_executed=False))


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
            text = messages[index - 1]['content'].split('</think>', 1)[-1]
            official_calls(text, row['system_prompt_mode'] == 'official-read')
        except RecoverableToolError as error:
            expected = feedback(str(error), index - 1)
            if message != expected:
                raise ValueError('invalid tool recovery feedback') from None
        else:
            raise ValueError('tool recovery without a rejected call')
        skipped.update((index - 1, index))
    return skipped
