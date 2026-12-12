"""Pinned FlashRAG wiki18 download, independent of hf-xet reconstruction."""
from pathlib import Path
from urllib.parse import urlsplit

from search_comp.data.qa_registry import CORPUS_FILE, REPO, REVISION
from .resumable import download, verify_file

SIZE = 5130719280
SHA256 = 'e5b987a0ce4f6c5fff788162f50c70d41f10fb7762daba507a96a3ad7bb956db'


def verify(filename):
    return verify_file(filename, SHA256, SIZE)


def fetch(*, endpoint, engine='auto', connections=8, attempts=5, output_dir=None):
    """Main QA and standalone entry share the exact same persistent partial/cache."""
    from search_comp.experiments.runtime import ROOT
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(REPO, CORPUS_FILE, repo_type='dataset', revision=REVISION)
    if isinstance(cached, str):
        result = verify(Path(cached))
        print(f'[download] reused verified Hub cache: {result}', flush=True)
        return result
    if engine in {'hub', 'xet', 'hf-transfer'}:
        from .downloads import hub_file
        return verify(Path(hub_file(REPO, CORPUS_FILE, repo_type='dataset', revision=REVISION, endpoint=endpoint)))
    output = Path(output_dir) if output_dir else ROOT / 'artifacts/cache/qa-evidence/wiki18_100w_bcafb8dd'
    url = f'{endpoint.rstrip("/")}/datasets/{REPO}/resolve/{REVISION}/{CORPUS_FILE}'
    return download(url, output / 'wiki18_100w.zip', sha256=SHA256, size=SIZE,
                    engine=engine, connections=connections, attempts=attempts)


def download_wiki18(*, output_dir, engine, connections, attempts, endpoint, environment):
    from search_comp.experiments.runtime import configure, job, path, stamp
    configure(environment)
    parts = urlsplit(endpoint)
    if parts.scheme != 'https' or not parts.netloc or parts.username or parts.query or parts.fragment or parts.path not in {'', '/'}:
        raise ValueError('ENDPOINT must be an HTTPS origin, e.g. https://huggingface.co')
    output = path(output_dir)
    with job(output / 'jobs' / stamp('download'), 'download_wiki18',
             dict(output_dir=str(output), engine=engine, connections=connections, attempts=attempts,
                  endpoint=endpoint, repo=REPO, revision=REVISION, sha256=SHA256, size=SIZE)):
        result = fetch(endpoint=endpoint, engine=engine, connections=connections,
                       attempts=attempts, output_dir=output)
    print(f'CORPUS_SOURCE=wiki18_100w\nCORPUS_PATH={result}', flush=True)
    return result
