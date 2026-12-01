"""Bridge DeepSeek function calls to the baseline browser and training text."""
import copy
import json

from search_comp.offline.native_browser import TOOLS

API_HISTORY_VERSION = 'deepseek-browser-tools-v3-original-messages'
API_NAMES = {tool['function']['name'].replace('.', '_'): tool['function']['name'] for tool in TOOLS}


def api_tools():
    """DeepSeek permits underscores, but not dots, in function names."""
    tools = copy.deepcopy(list(TOOLS))
    for tool in tools:
        tool['function']['name'] = tool['function']['name'].replace('.', '_')
    return tools


def training_system(system):
    """Expose baseline schemas to the existing text-based ChatML dataset."""
    return (system + '\n\n# Tools\n<tools>\n'
            + '\n'.join(json.dumps(tool['function'], ensure_ascii=False, sort_keys=True) for tool in TOOLS)
            + '\n</tools>\nEmit calls as <tool_call>{"name":"browser.search",'
            '"arguments":{"query":"..."}}</tool_call>. Use browser.open and browser.find '
            'with the schemas above. Observations arrive in <tool_response>...</tool_response>.')


def browser_calls(message):
    """Validate API calls before executing a batch; never interpret DSML as prose."""
    content = message.get('content') or ''
    if any(marker in content for marker in ('<｜｜DSML｜｜', '</｜｜DSML｜｜',
                                            '<tool_call', '</tool_call', '<function=')):
        raise ValueError('expected_native_browser_calls')
    calls = message.get('tool_calls')
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise ValueError('invalid_browser_calls')
    structured, seen = [], set()
    for call in calls:
        if not isinstance(call, dict) or call.get('type') != 'function':
            raise ValueError('invalid_browser_calls')
        call_id, function = call.get('id'), call.get('function')
        if not isinstance(call_id, str) or not call_id or call_id in seen or not isinstance(function, dict):
            raise ValueError('invalid_browser_calls')
        seen.add(call_id)
        name = API_NAMES.get(function.get('name'))
        if name is None:
            raise ValueError('unknown_browser_tool')
        try:
            arguments = json.loads(function['arguments'])
        except (KeyError, TypeError, ValueError):
            raise ValueError('invalid_browser_arguments') from None
        if not isinstance(arguments, dict):
            raise ValueError('invalid_browser_arguments')
        structured.append(dict(id=call_id, type='function', function=dict(name=name, arguments=arguments)))
    return structured


def training_reply(message, calls):
    """Keep reasoning and visible prose; normalize only the API action envelope."""
    reasoning = message.get('reasoning_content') or ''
    text = ('<think>' + reasoning + '</think>\n' if reasoning else '') + (message.get('content') or '')
    for call in calls:
        text += '\n<tool_call>' + json.dumps(call['function'], ensure_ascii=False, sort_keys=True) + '</tool_call>'
    return text
