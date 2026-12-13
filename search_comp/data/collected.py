"""Identity of locally collected teacher trajectories; never alias upstream SFT."""

SOURCE = 'browsecomp-plus-deepseek-trajectories'
HOTPOT_SOURCE = 'hotpotqa-deepseek-trajectories'
MUSIQUE_SOURCE = 'musique-deepseek-trajectories'
from .qa_registry import QA_SOURCES
SOURCES = {SOURCE, *QA_SOURCES.values()}


def explanation_citations(row):
    import re
    explanation = re.split(r'^\s*(?:\*\*)?Exact Answer(?:\*\*)?\s*:',
                           row.get('final_response', ''), maxsplit=1, flags=re.M | re.I)[0]
    return {part.strip() for block in re.findall(r'\[([^\[\]\n]+)\]', explanation)
            for part in block.split(',') if part.strip()}


def validate_training_evidence(row):
    """Check visible evidence and citations; this is not an entailment judge."""
    datasets = {source: dataset for dataset, source in QA_SOURCES.items()}
    dataset = datasets.get(row.get('source'))
    if dataset is None:
        return
    label = 'hotpot' if dataset == 'hotpotqa' else dataset
    import json

    if (row.get('upstream_dataset') != dataset or row.get('upstream_split') != 'train'
            or row.get('system_prompt_mode') not in {'official', 'official-read'}):
        raise ValueError(f'invalid_{label}_collection_provenance')
    discovered, observed = set(), set()
    for execution in row.get('tool_executions', []):
        body = json.loads(execution['result'])
        if execution['name'] == 'search':
            if not isinstance(body, list):
                raise ValueError(f'invalid_{label}_search_result')
            ids = {str(doc['docid']) for doc in body if isinstance(doc, dict) and doc.get('snippet', '').strip()}
            discovered.update(ids)
            observed.update(ids)
        elif execution['name'] == 'get_document':
            docid = execution['arguments']['docid']
            if (row['system_prompt_mode'] != 'official-read' or docid not in discovered or not isinstance(body, dict)
                    or str(body.get('docid')) != docid or not body.get('text', '').strip()):
                raise ValueError(f'invalid_{label}_document_read')
            observed.add(docid)
            if 'context_docids' in body:
                from search_comp.offline.passage_context import visible_passages
                if dataset != 'nq':
                    raise ValueError(f'invalid_{label}_reading_context')
                ids = visible_passages(body)
                discovered.update(ids)
                observed.update(ids)
    citations = explanation_citations(row)
    if not discovered or not citations or not citations <= observed:
        raise ValueError(f'missing_or_unobserved_{label}_citation')


# Keep the public HotpotQA validator name for existing consumers.
validate_hotpot_evidence = validate_training_evidence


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
    if (row.get('source') != source.split('/')[0] or row.get('source') not in SOURCES
            or row.get('protocol') not in {VERSION, NATIVE_VERSION}):
        raise ValueError('expected verified collected trajectory identity')
    if (row.get('status') != 'completed' or row.get('correctness') != 'Correct'
            or row.get('judge_score') != 1):
        raise ValueError('only completed, locally verified correct trajectories may train')
    if row.get('question_id') != question_key(row['question']):
        raise ValueError('collected question identity differs from the original question')
    validate(row)
    validate_browser_evidence(row)
    validate_training_evidence(row)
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
