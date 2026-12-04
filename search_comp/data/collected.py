"""Identity of locally collected teacher trajectories; never alias upstream SFT."""

SOURCE = 'browsecomp-plus-deepseek-trajectories'


def validate_browser_evidence(row):
    """Do not judge or train browser answers that never retrieved any evidence."""
    if row.get('call_protocol') != 'qwen-native':
        return
    from .openseeker import RESPONSE_RE, parse_calls
    from .qwen_native import VERSION as NATIVE_VERSION

    messages = row['messages']
    native = row.get('protocol') == NATIVE_VERSION
    if native:
        calls = sum(len(m.get('tool_calls', [])) for m in messages if m['role'] == 'assistant')
        observed = any(m['role'] == 'tool' and m['content'].strip() for m in messages[2:])
    else:
        calls = sum(len(parse_calls(m['content'], 'qwen-native')) for m in messages if m['role'] == 'assistant')
        observed = any(m['role'] == 'user' and any(body.strip() for body in RESPONSE_RE.findall(m['content']))
                       for m in messages[2:])
    counts = row.get('tool_call_counts', {})
    executed = any(type(value) is int and value > 0 for value in counts.values())
    if not calls or not observed or not row.get('retrieved_docids') or not executed:
        raise ValueError('missing_browser_evidence')


def normalize_collected(row, source=SOURCE, index=0, *, recovery_policy='exclude'):
    from .official_native import from_api as official_from_api
    row = official_from_api(row)
    from .openseeker import VERSION, question_key, validate
    from .qwen_native import VERSION as NATIVE_VERSION, from_api
    if row.get('source') != SOURCE or row.get('protocol') not in {VERSION, NATIVE_VERSION}:
        raise ValueError('expected verified collected trajectory identity')
    if (row.get('status') != 'completed' or row.get('correctness') != 'Correct'
            or row.get('judge_score') != 1):
        raise ValueError('only completed, locally verified correct trajectories may train')
    if row.get('question_id') != question_key(row['question']):
        raise ValueError('collected question identity differs from the original question')
    validate(row)
    validate_browser_evidence(row)
    from .trajectory_quality import SUPERVISION_VERSION, error_counts
    if recovery_policy not in {'exclude', 'mask'}:
        raise ValueError('invalid recovery policy')
    row = dict(row, error_counts=error_counts(row))
    if any('tool_call_error' in message for message in row['messages']):
        if recovery_policy == 'exclude':
            raise ValueError('recovered_tool_errors_excluded_from_training')
        row['recovery_supervision'] = SUPERVISION_VERSION
    if row.get('call_protocol') == 'qwen-native':
        row = from_api(row)
    return row
