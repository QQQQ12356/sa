#!/usr/bin/env python3
"""Render dataset JSONL files or prepared dataset directories as offline HTML."""
import json
import re
from pathlib import Path


DEFAULT_TEMPLATE = Path(__file__).resolve().parents[2] / 'scripts' / 'templates' / '40_dataset.html'
OBSERVATION = re.compile(r'<(tool_response|information)>(.*?)</\1>', re.S)
SPLIT_GROUPS = (('train', 'validation', 'test'), ('trajectories', 'failures'),
                ('scored', 'verified'), ('normalized',), ('rejected',))
SPLITS = {'auto', 'all', *(name for group in SPLIT_GROUPS for name in group)}
METADATA_FILES = ('manifest.json', 'collection.json', 'summary.json', 'progress.json')


def resolve_sources(source, split='auto'):
    """Resolve one data stage; never double-count scored and verified exports."""
    source = Path(source)
    if split not in SPLITS:
        raise ValueError(f'unsupported split {split!r}; choose from {", ".join(sorted(SPLITS))}')
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f'dataset directory or JSONL file does not exist: {source}')
    if split in {'auto', 'all'}:
        group = next((group for group in SPLIT_GROUPS if any((source / f'{name}.jsonl').is_file()
                                                            for name in group)), None)
        if group is None:
            raise ValueError(f'{source}: no supported dataset JSONL files; select a prepared, collection or judgment directory')
        # verified is a subset of scored; normalized/rejected are not extra splits.
        names = group if split == 'all' and group != ('scored', 'verified') else group[:1]
        sources = [source / f'{name}.jsonl' for name in names if (source / f'{name}.jsonl').is_file()]
        if not sources:
            sources = [source / f'{name}.jsonl' for name in group if (source / f'{name}.jsonl').is_file()][:1]
        return sources
    filename = source / f'{split}.jsonl'
    if not filename.is_file():
        raise FileNotFoundError(f'{filename}: split is absent; use SPLIT=auto or select an existing JSONL')
    return [filename]


def prepare_record(row, source, line_number):
    messages = row.get('messages', row.get('trajectory', []))
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError('messages/trajectory must be a list of objects')
    observations = []
    seen_assistant = False
    for index, message in enumerate(messages):
        role = message.get('role')
        content = message.get('content') or ''
        if not isinstance(content, str):
            continue  # Non-text content is preserved in the raw message view.
        if role in ('tool', 'tool_output') and content:
            observations.append(dict(message=index, kind='raw_tool', text=content))
        elif role == 'user':
            for match in OBSERVATION.finditer(content):
                # Match the prepared OpenSeeker / Search-R1 role boundaries;
                # do not count protocol examples quoted in system/assistant text.
                eligible = (index > 1 if match[1] == 'tool_response' else
                            seen_assistant and match.group(0).strip() == content.strip())
                if eligible and match[2]:
                    observations.append(dict(message=index, kind=match[1], text=match[2]))
        if role in ('assistant', 'reasoning', 'tool_call', 'answer'):
            seen_assistant = True
    question = row.get('question') or row.get('query') or next(
        (m.get('content', '') for m in messages if m.get('role') == 'user'), '')
    return dict(
        id=row.get('id', f'{source.name}:{line_number}'), source=str(source), line=line_number,
        question=question, messages=messages, observations=observations,
        observation_chars=sum(len(o['text']) for o in observations), raw=row,
    )


def render_report(source, destination, *, split='auto', limit=0, offset=0,
                  template=DEFAULT_TEMPLATE, title='数据集轨迹浏览器'):
    source, destination, template = Path(source), Path(destination), Path(template)
    if limit < -1 or offset < 0:
        raise ValueError('limit must be -1, 0 or positive; offset must be nonnegative')
    limit = max(0, limit)
    sources = resolve_sources(source, split)
    folder = source if source.is_dir() else source.parent
    protected = {p.resolve() for p in sources} | {template.resolve()}
    protected |= {(folder / name).resolve() for name in (*METADATA_FILES, 'state.sqlite')}
    if source.is_dir():
        protected |= {p.resolve() for p in source.iterdir() if p.is_file()}
    if destination.resolve() in protected:
        raise ValueError('output must not overwrite a dataset file or template')
    records, scanned = [], 0
    for path in sources:
        with path.open(encoding='utf-8-sig') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                if scanned < offset:
                    scanned += 1
                    continue
                if limit and len(records) >= limit:
                    break
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('expected a JSON object')
                    record = prepare_record(row, path, line_number)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                records.append(record)
        if limit and len(records) >= limit:
            break
    metadata = {name: json.loads((folder / name).read_text(encoding='utf-8'))
                for name in METADATA_FILES
                if (folder / name).is_file()}
    manifest = metadata.get('manifest.json', metadata.get('collection.json'))
    payload = json.dumps(dict(title=title, source=str(source), split=split if source.is_dir() else None,
                              offset=offset, limit=limit, records=records, manifest=manifest,
                              sources=[str(path) for path in sources], metadata=metadata),
                         ensure_ascii=False, allow_nan=False)
    payload = payload.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    markup = template.read_text(encoding='utf-8')
    if markup.count('__DATASET_DATA__') != 1:
        raise ValueError('template must contain exactly one __DATASET_DATA__ marker')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(markup.replace('__DATASET_DATA__', payload), encoding='utf-8')
    return len(records)
