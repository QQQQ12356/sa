"""Dataset-specific official evidence: stream archives and ignore QA labels."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import unicodedata
from urllib.parse import unquote, urlsplit
import zipfile

from .assets import WIKI_MD5, WIKI_URL, digest, download_file
from .data import EmptyDocumentError, document as hotpot_document, iter_jsonl, records, required_text, strip_html

NQ_REPO = 'google-research-datasets/natural_questions'
NQ_REVISION = 'e8103d566bef4154c2c12b17c6095ec5275840cc'
URLS = {
    'hotpotqa': ('hotpot-abstracts-20171001', WIKI_URL),
    'triviaqa': ('triviaqa-rc-v1', 'https://nlp.cs.washington.edu/triviaqa/data/triviaqa-rc.tar.gz'),
    '2wikimultihopqa': ('2wiki-paragraphs-20210407',
                       'https://dl.dropboxusercontent.com/s/wlhw26kik59wbh8/para_with_hyperlink.zip'),
}
SCOPES = {
    'hotpotqa': 'Official HotpotQA 2017 Wikipedia abstracts (fullwiki retrieval corpus)',
    'nq': 'Official NQ train+validation Wikipedia document evidence pool; not full Wikipedia',
    'triviaqa': 'Official TriviaQA RC Wikipedia+web evidence pool; not full Wikipedia',
    '2wikimultihopqa': 'Official 2Wiki paragraph release (including hyperlink resource); not full Wikipedia',
}


def download(root, dataset, revision=None, local_path=None):
    """Keep source revisions independent of the FlashRAG question release."""
    if local_path:
        if revision:
            raise ValueError('local CORPUS_PATH is identified by SHA256; leave CORPUS_REVISION empty')
        filename = Path(local_path).resolve()
        if not filename.exists():
            raise FileNotFoundError(filename)
        names = sorted(p for p in filename.rglob('*') if p.is_file()) if filename.is_dir() else [filename]
        if filename.is_dir():
            suffixes = {
                'nq': ('.parquet', '.jsonl', '.jsonl.gz'),
                'hotpotqa': ('.tar', '.bz2', '.gz', '.jsonl', '.json'),
                'triviaqa': ('.tar.gz', '.tgz'),
                '2wikimultihopqa': ('.zip', '.jsonl', '.jsonl.gz'),
            }[dataset]
            names = [p for p in names if p.name.endswith(suffixes) and '.cache' not in p.parts]
        if not names:
            raise ValueError('CORPUS_PATH is empty')
        files = {str(p.relative_to(filename)) if filename.is_dir() else p.name:
                 dict(path=str(p), sha256=digest(p)) for p in names}
        return dict(kind='local-official-format', dataset=dataset, local_path=str(filename),
                    canonical=False, scope=SCOPES[dataset] + ' (explicit local import)', files=files)
    if dataset == 'nq':
        from huggingface_hub import HfApi
        from search_comp.offline.downloads import hub_files
        api = HfApi()
        commit = api.dataset_info(NQ_REPO, revision=revision or NQ_REVISION).sha
        names = sorted(n for n in api.list_repo_files(NQ_REPO, repo_type='dataset', revision=commit)
                       if n.startswith(('default/train-', 'default/validation-')) and n.endswith('.parquet'))
        if not any(n.startswith('default/train-') for n in names) or not any(n.startswith('default/validation-') for n in names):
            raise ValueError('official NQ snapshot requires train and validation document shards')
        files = {}
        for name, downloaded in hub_files(NQ_REPO, names, repo_type='dataset', revision=commit):
            filename = Path(downloaded)
            files[name] = dict(path=str(filename.resolve()), sha256=digest(filename))
        return dict(kind='hf-official', repo=NQ_REPO, revision=commit, dataset=dataset,
                    canonical=False, scope=SCOPES[dataset], files=files)
    from search_comp.experiments.runtime import ROOT
    if revision:
        raise ValueError('CORPUS_REVISION is only supported for the official NQ Hub snapshot')
    release, url = URLS[dataset]
    name = PurePosixPath(urlsplit(url).path).name
    filename = ROOT / 'artifacts/cache/qa-evidence' / release / name
    download_file(url, filename, md5=WIKI_MD5 if dataset == 'hotpotqa' else None)
    # Reject login/error pages instead of publishing them as an evidence archive.
    valid = zipfile.is_zipfile(filename) if dataset == '2wikimultihopqa' else tarfile.is_tarfile(filename)
    if not valid:
        raise ValueError(f'official {dataset} resource is not a valid archive; use CORPUS_PATH for a local copy')
    return dict(kind='official-release', release=release, url=url, dataset=dataset,
                canonical=dataset == 'hotpotqa', scope=SCOPES[dataset],
                files={name: dict(path=str(filename.resolve()), sha256=digest(filename))})


def verify(resource, dataset):
    if resource.get('dataset') != dataset or not resource.get('files'):
        raise ValueError('invalid official evidence identity')
    if resource.get('kind') == 'hf-official':
        if dataset != 'nq' or resource.get('repo') != NQ_REPO or not resource.get('revision'):
            raise ValueError('invalid official NQ repository/revision')
        names = resource['files']
        if (any(not n.startswith(('default/train-', 'default/validation-')) or not n.endswith('.parquet') for n in names)
                or not any(n.startswith('default/train-') for n in names)
                or not any(n.startswith('default/validation-') for n in names)):
            raise ValueError('invalid official NQ shard selection')
    if resource.get('kind') == 'official-release':
        release, url = URLS[dataset]
        if resource.get('release') != release or resource.get('url') != url:
            raise ValueError('official evidence release changed')
    if resource.get('kind') not in {'hf-official', 'official-release', 'local-official-format'}:
        raise ValueError('unknown official evidence format')
    for item in resource['files'].values():
        if digest(item['path']) != item['sha256']:
            raise ValueError('official evidence checksum changed')


def normalized_document(dataset, title, text, source_url='', sentences=None):
    title = ' '.join(unicodedata.normalize('NFC', required_text(title, 'evidence title')).split())
    text = ' '.join(unicodedata.normalize('NFC', required_text(text, 'evidence text')).split())
    identity = hashlib.sha256(json.dumps([title, text], ensure_ascii=False).encode('utf-8')).hexdigest()
    return dict(id=f'{dataset}-{identity}', title=title, text=text,
                source_url=source_url, sentences=sentences or [])


def nq_document(raw):
    document = raw.get('document', raw)
    title = document.get('title', raw.get('document_title'))
    url = document.get('url', raw.get('document_url', ''))
    tokens = document.get('tokens', raw.get('document_tokens'))
    if isinstance(tokens, dict):
        words = tokens.get('token', [])
        flags = tokens.get('is_html', tokens.get('html_token', []))
        if len(words) != len(flags):
            raise ValueError('NQ token/HTML flag lengths differ')
        text = ' '.join(word for word, flag in zip(words, flags) if not flag)
    elif isinstance(tokens, list):
        text = ' '.join(item['token'] for item in tokens if not item.get('is_html', item.get('html_token', False)))
    elif raw.get('document_text'):
        text = strip_html(raw['document_text'])
    else:
        text = strip_html(document.get('html', raw.get('document_html', '')))
    if not title:
        title = unquote(urlsplit(url).path.rstrip('/').rsplit('/', 1)[-1]).replace('_', ' ')
    if not text.strip():
        return None
    row = normalized_document('nq', title, text, url)
    query = raw.get('question', raw.get('question_text'))
    if isinstance(query, dict):
        query = query.get('text')
    original_id = raw.get('id', raw.get('example_id'))
    if isinstance(query, str) and query.strip() and original_id is not None:
        # Consumed by preparation for ID provenance; never written into corpus text.
        row['_source_question'] = dict(id=str(original_id), query=query)
    return row


def documents(resource, dataset):
    for name, metadata in sorted(resource['files'].items()):
        filename = Path(metadata['path'])
        if dataset == 'triviaqa':
            with tarfile.open(filename, 'r|gz') as archive:
                for member in archive:
                    parts = PurePosixPath(member.name).parts
                    if (not member.isfile() or 'evidence' not in parts or
                            not member.name.endswith('.txt') or
                            not any(part in {'web', 'wikipedia'} for part in parts)):
                        continue
                    # TextIOWrapper probes seekability, unsupported by tar's stream mode.
                    with archive.extractfile(member) as stream:
                        body = stream.read().decode('utf-8')
                    if not body.strip():
                        continue
                    title = body.splitlines()[0].strip() or PurePosixPath(member.name).stem
                    yield normalized_document(dataset, title, body)
        elif dataset == '2wikimultihopqa':
            if zipfile.is_zipfile(filename):
                with zipfile.ZipFile(filename) as archive:
                    members = sorted(n for n in archive.namelist() if n.endswith('.jsonl') and not n.startswith('__MACOSX/'))
                    if not members:
                        raise ValueError('2Wiki evidence ZIP contains no JSONL paragraphs')
                    for member in members:
                        with archive.open(member) as stream, io.TextIOWrapper(stream, encoding='utf-8') as text:
                            for raw in iter_jsonl(text):
                                yield two_wiki_document(raw)
            else:
                for raw in records(filename):
                    yield two_wiki_document(raw)
        elif dataset == 'nq':
            columns = ['id', 'document', 'question'] if filename.suffix == '.parquet' else None
            for raw in records(filename, parquet_columns=columns):
                row = nq_document(raw)
                if row:
                    yield row
        elif dataset == 'hotpotqa':
            for raw in records(filename):
                try:
                    yield hotpot_document(raw, 'hotpotqa')
                except EmptyDocumentError:
                    continue


def two_wiki_document(raw):
    sentences = raw.get('sentences')
    if not isinstance(sentences, list) or not sentences or any(not isinstance(s, str) for s in sentences):
        raise ValueError('2Wiki evidence requires title and sentence list')
    return normalized_document('2wikimultihopqa', raw['title'], ' '.join(sentences), sentences=sentences)


def chunk_documents(rows, words=0):
    """Split long evidence independently of questions/answers, with stable IDs."""
    if type(words) is not int or words < 0:
        raise ValueError('CORPUS_CHUNK_WORDS must be nonnegative; 0 keeps whole documents')
    try:
        for row in rows:
            tokens = row['text'].split() if words else []
            if not words or len(tokens) <= words:
                yield row
                continue
            for offset in range(0, len(tokens), words):
                yield dict(row, id=f"{row['id']}:w{words}:{offset // words}",
                           text=' '.join(tokens[offset:offset + words]), sentences=[])
    finally:
        close = getattr(rows, 'close', None)
        if close:
            close()
