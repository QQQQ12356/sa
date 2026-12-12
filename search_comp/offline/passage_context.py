"""Versioned reading windows over the unchanged wiki18 retrieval passages."""
POLICY = dict(version='wiki18-neighbors-v1', before=1, after=1,
              grouping='contiguous-source-title-and-id')


def context_response(anchor, documents):
    """Keep passage IDs visible so neighboring evidence can be cited precisely."""
    return dict(docid=str(anchor),
                text='\n\n'.join(f"[{doc['docid']}]\n{doc['text']}" for doc in documents),
                context_docids=[str(doc['docid']) for doc in documents])


def visible_passages(body):
    """Validate the expanded wire format before accepting neighbor citations."""
    ids = body.get('context_docids')
    if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
            or any(not isinstance(i, str) or not i or not i.isascii() or not i.isdigit() for i in ids)
            or len(set(ids)) != len(ids) or body.get('docid') not in ids
            or not isinstance(body.get('text'), str)):
        raise ValueError('invalid_reading_context')
    text = body['text']
    prefix = f'[{ids[0]}]\n'
    if not text.startswith(prefix):
        raise ValueError('invalid_reading_context')
    remainder = text[len(prefix):]
    for docid in ids[1:]:
        part, separator, remainder = remainder.partition(f'\n\n[{docid}]\n')
        if not separator or not part.strip():
            raise ValueError('invalid_reading_context')
    if not remainder.strip():
        raise ValueError('invalid_reading_context')
    return set(ids)
