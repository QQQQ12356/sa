"""Identity of locally collected teacher trajectories; never alias upstream SFT."""

SOURCE = 'browsecomp-plus-deepseek-trajectories'


def validate_browser_evidence(row):
    """Do not judge or train browser answers that never retrieved any evidence."""
    if row.get('call_protocol') != 'qwen-native':
        return
    from .openseeker import RESPONSE_RE, parse_calls

    messages = row['messages']
    calls = sum(len(parse_calls(m['content'], 'qwen-native')) for m in messages if m['role'] == 'assistant')
    observed = any(m['role'] == 'user' and any(
        body.strip() for body in RESPONSE_RE.findall(m['content'])) for m in messages[2:])
    counts = row.get('tool_call_counts', {})
    executed = any(type(value) is int and value > 0 for value in counts.values())
    if not calls or not observed or not row.get('retrieved_docids') or not executed:
        raise ValueError('missing_browser_evidence')


def normalize_collected(row, source=SOURCE, index=0):
    from .openseeker import VERSION, question_key, validate
    if row.get('source') != SOURCE or row.get('protocol') != VERSION:
        raise ValueError('expected verified collected trajectory identity')
    if (row.get('status') != 'completed' or row.get('correctness') != 'Correct'
            or row.get('judge_score') != 1):
        raise ValueError('only completed, locally verified correct trajectories may train')
    if row.get('question_id') != question_key(row['question']):
        raise ValueError('collected question identity differs from the original question')
    validate(row)
    validate_browser_evidence(row)
    return row
