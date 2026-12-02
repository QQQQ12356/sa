"""Structured browser trajectories encoded exactly like the native Qwen agent."""
import hashlib
import json
import re

from search_comp.evaluation.qwen_native_browser import (
    CONTEXT_VERSION, TOOL_RESULT_CHARS, context_messages, encode_prompt, has_final_answer, render_prompt, system_prompt,
)
from search_comp.offline.native_browser import TOOLS

VERSION = 'qwen-native-browser-v1'
NAMES = {tool['function']['name'] for tool in TOOLS}


def validate(row):
    if row.get('call_protocol') != 'qwen-native':
        raise ValueError('native trajectories require call_protocol=qwen-native')
    messages = row['messages']
    if len(messages) < 3 or [m['role'] for m in messages[:2]] != ['system', 'user']:
        raise ValueError('expected native system, question and assistant trajectory')
    if row.get('question', messages[1]['content']) != messages[1]['content']:
        raise ValueError('native question differs from the original user message')
    system = messages[0]['content']
    day = re.search(r"Today's date: (\d{4}-\d{2}-\d{2})", system)
    if day is None or system != system_prompt(day[1]):
        raise ValueError('native system must match the baseline prompt exactly')
    if row.get('tools', list(TOOLS)) != list(TOOLS) or row.get('context_policy', CONTEXT_VERSION) != CONTEXT_VERSION:
        raise ValueError('native tools/context differs from the baseline')
    pending, seen = [], set()
    for message in messages[2:]:
        if not isinstance(message.get('content'), str):
            raise ValueError('native messages require text content')
        if message['role'] == 'assistant':
            if pending:
                raise ValueError('native tool call without observation')
            if not isinstance(message.get('reasoning_content', ''), str):
                raise ValueError('native reasoning must be text')
            for call in message.get('tool_calls', []):
                key, function = call.get('id'), call['function']
                if (not isinstance(key, str) or not key or key in seen or call.get('type') != 'function'
                        or function.get('name') not in NAMES or not isinstance(function.get('arguments'), dict)):
                    raise ValueError('invalid native tool call')
                seen.add(key)
                pending.append(key)
        elif message['role'] == 'tool':
            if not pending or message.get('tool_call_id') != pending.pop(0):
                raise ValueError('orphan or out-of-order native tool observation')
            if not message['content'].strip():
                raise ValueError('empty native tool observation')
        else:
            raise ValueError('native observations must use the tool role')
    final = messages[-1]
    if pending or final['role'] != 'assistant' or final.get('tool_calls') or not has_final_answer(final['content']):
        raise ValueError('incomplete native final answer')
    if not isinstance(row.get('answer'), str) or not row['answer'].strip():
        raise ValueError('expected nonempty reference answer')
    pages = {}
    for message in context_messages(messages):
        if message['role'] == 'tool':
            cursor = re.match(r'\[(\d+)\]', message['content'])
            if cursor:
                pages[cursor[1]] = {int(line) for line in re.findall(r'(?m)^L(\d+):', message['content'])}
    for cursor, begin, end in re.findall(r'【(\d+)†L(\d+)(?:-L?(\d+))?】', final['content']):
        if (cursor not in pages or int(begin) > int(end or begin)
                or not all(line in pages[cursor] for line in range(int(begin), int(end or begin) + 1))):
            raise ValueError('native citation refers to unseen browser lines')
    references = set(pages) | set(map(str, row.get('retrieved_docids', []))) | set(map(str, row.get('visited_docids', [])))
    if any(reference not in references for reference in re.findall(r'\[(\d+)\]', final['content'])):
        raise ValueError('native citation refers to unseen browser evidence')


def from_api(row):
    """Upgrade v3 API archives without changing the append-only API transcript."""
    if row.get('protocol') == VERSION:
        validate(row)
        return row
    from search_comp.experiments.browser_teacher import browser_calls

    if row.get('api_history_version') != 'deepseek-browser-tools-v3-original-messages':
        raise ValueError('native conversion requires a successful v3 API tools archive')
    history = row.get('api_messages', [])
    messages = []
    for message in history:
        if message['role'] == 'tool' and context_messages([message])[0]['content'] != message['content']:
            raise ValueError('legacy teacher saw oversized observations; recollect with the shared context policy')
        current = dict(message)
        if current['role'] == 'assistant':
            calls = browser_calls(current)
            current = dict(role='assistant', content=current.get('content') or '',
                           reasoning_content=current.get('reasoning_content') or '')
            if calls:
                current.update(tool_calls=calls, parallel_tool_calls=len(calls) > 1)
        messages.append(current)
    result = dict(row, protocol=VERSION, messages=messages, tools=list(TOOLS),
                  context_policy=CONTEXT_VERSION, call_protocol='qwen-native')
    validate(result)
    return result


def tokenizer_identity(tokenizer):
    template = tokenizer.chat_template
    if not template:
        raise ValueError('qwen-native requires the model chat template')
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    value = dict(template=template, backend=backend)
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def encoding_contract(tokenizer):
    return dict(protocol=VERSION, context_policy=CONTEXT_VERSION,
                tool_result_chars=TOOL_RESULT_CHARS,
                tokenizer_sha256=tokenizer_identity(tokenizer),
                tools_sha256=hashlib.sha256(json.dumps(TOOLS, sort_keys=True).encode()).hexdigest(),
                observation_window=0)


def collection_environment(evidence, revisions):
    """Resolve actual attempt revisions, rather than certifying the latest config."""
    keys = ('benchmark_dir', 'retriever', 'topk', 'max_turns', 'tool_count',
            'vector_index_dir', 'embedding_model_path', 'index')
    identities = {}
    for record in evidence:
        current = record['collection_identity']
        revision = hashlib.sha256(json.dumps(current, ensure_ascii=False, sort_keys=True,
                                             default=str).encode()).hexdigest()
        identities[revision] = current
        identities.update({entry['revision']: entry['identity']
                           for entry in record.get('collection_identity_history', [])})
    if not revisions or None in revisions or not revisions <= identities.keys():
        raise ValueError('native collection revision is missing from the judgment archive')
    if any(identities[revision].get('browser_tools', list(TOOLS)) != list(TOOLS) for revision in revisions):
        raise ValueError('collected browser schemas differ from the native training tools')
    environments = {json.dumps({key: identities[revision].get(key) for key in keys}, sort_keys=True)
                    for revision in revisions}
    if len(environments) != 1:
        raise ValueError('prepare native trajectories with one retrieval and budget configuration')
    return json.loads(environments.pop())


def verify_evaluation_tokenizer(tokenizer, run_dir, index_metadata=None):
    """Checkpoint tokenizers must retain the training template and vocabulary."""
    if run_dir is None:
        return
    from pathlib import Path
    spec = json.loads((Path(run_dir) / 'experiment.json').read_text(encoding='utf-8'))
    manifest = spec.get('dataset_manifest', {})
    if manifest.get('protocol') == VERSION:
        model = spec['training_config']['model_name_or_path']
        if manifest.get('native_encoding', {}).get(model) != encoding_contract(tokenizer):
            raise ValueError('evaluation tokenizer/template/context differs from native training')
        expected = manifest.get('native_environment', {}).get('index')
        if expected is not None and json.dumps(expected, sort_keys=True) != json.dumps(index_metadata, sort_keys=True):
            raise ValueError('evaluation corpus/index fingerprints differ from native training')


def encode(messages, tokenizer, *, loss_segments=None, return_loss_segment_ids=False, **kwargs):
    """Supervise assistant continuations only; verify every inference prefix."""
    from search_comp.loss_segments import LossSegmentConfig, SEGMENT_IGNORE, SEGMENT_IDS, _char_labels

    loss = LossSegmentConfig.from_dict(loss_segments)
    if any(m['role'] == 'user' for m in messages[2:]):
        raise ValueError('qwen-native encoding requires structured tool messages; prepare from the API archive')
    segmented = return_loss_segment_ids or not loss.is_default
    messages = context_messages(messages)
    encoded = encode_prompt(tokenizer, messages, beacon=True, generation_prompt=False)
    ids = encoded['input_ids']
    prompt = render_prompt(tokenizer, messages, generation_prompt=False)
    labels = [-100] * len(ids)
    segment_ids = [SEGMENT_IGNORE] * len(ids) if segmented else None
    offsets = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    for index, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        before = render_prompt(tokenizer, messages[:index])
        after = render_prompt(tokenizer, messages[:index + 1], generation_prompt=False)
        prefix = encode_prompt(tokenizer, messages[:index])['input_ids']
        end = tokenizer.encode(after, add_special_tokens=False)
        if (not after.startswith(before) or not prompt.startswith(after)
                or end[:len(prefix)] != prefix or ids[:len(end)] != end):
            raise ValueError('native template changes a training/inference prefix')
        labels[len(prefix):len(end)] = ids[len(prefix):len(end)]
        if segmented:
            # Include the generation prefix so reasoning already opened by the template
            # receives think_content labels; tool text never affects assistant categories.
            start = before.rfind('<|im_start|>assistant')
            if start < 0:
                raise ValueError('native template lacks an assistant generation prefix')
            categories = _char_labels(after[start:])
            for token in range(len(prefix), len(end)):
                position = offsets[token][0] - start
                segment_ids[token] = SEGMENT_IDS[categories[position]]
    if not any(label != -100 for label in labels):
        raise ValueError('native trajectory has no assistant targets')
    return dict(encoded, labels=labels, loss_segment_ids=segment_ids,
                question=messages[1]['content'],
                n_turns=sum(m['role'] == 'assistant' for m in messages),
                n_searches=sum(len(m.get('tool_calls', [])) for m in messages))
