"""One transport policy for Hub snapshots, dataset shards and official URL assets."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from fnmatch import fnmatch
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import urllib.request
import urllib.error
from urllib.parse import urlsplit

from . import resumable

ENGINES = {'hub', 'xet', 'hf-transfer', 'auto', 'aria2', 'curl'}


def ordered_files(items, fetch, workers):
    """Only queue the active window; a failed shard must not start the whole dataset."""
    items = iter(items)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    try:
        for _ in range(workers):
            item = next(items, None)
            if item is None:
                break
            pending.append(pool.submit(fetch, item))
        while pending:
            yield pending.popleft().result()
            item = next(items, None)
            if item is not None:
                pending.append(pool.submit(fetch, item))
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


def settings():
    def number(name, default, maximum):
        value = int(os.environ.get(name, default))
        if not 1 <= value <= maximum:
            raise ValueError(f'{name} must be in 1..{maximum}')
        return value
    engine = os.environ.get('SA_DOWNLOAD_ENGINE', 'hub')
    http_engine = os.environ.get('SA_DOWNLOAD_HTTP_ENGINE', 'auto')
    endpoint = os.environ.get('SA_DOWNLOAD_ENDPOINT') or os.environ.get('HF_ENDPOINT', 'https://huggingface.co')
    parts = urlsplit(endpoint)
    if parts.scheme != 'https' or not parts.netloc or parts.username or parts.path not in {'', '/'} or parts.query or parts.fragment:
        raise ValueError('download endpoint must be an HTTPS origin')
    if engine not in ENGINES or http_engine not in {'auto', 'aria2', 'curl'}:
        raise ValueError('DOWNLOAD_ENGINE=auto/aria2/curl/hub/xet/hf-transfer; HTTP_ENGINE=auto/aria2/curl')
    return dict(engine=engine, http_engine=http_engine, endpoint=endpoint.rstrip('/'),
                connections=number('SA_DOWNLOAD_CONNECTIONS', '8', 16),
                attempts=number('SA_DOWNLOAD_ATTEMPTS', '5', 100),
                workers=number('SA_DOWNLOAD_WORKERS', '2', 32))


def configure_transport():
    """Called before Hub imports; shell launchers also set these flags early."""
    config = settings()
    if os.environ.get('SA_DOWNLOAD_ENDPOINT'):
        os.environ['HF_ENDPOINT'] = config['endpoint']
    if config['engine'] == 'xet':
        os.environ['HF_HUB_DISABLE_XET'] = '0'
        os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
    elif config['engine'] == 'hf-transfer':
        os.environ['HF_HUB_DISABLE_XET'] = '1'
        os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    return config


def native(config):
    if config['engine'] not in {'hub', 'xet', 'hf-transfer'}:
        return False
    if config['engine'] == 'hf-transfer' and int(version('huggingface-hub').split('.')[0]) >= 1:
        raise RuntimeError('hf-transfer requires a separate huggingface-hub 0.x download environment; '
                           'the project 1.x environment does not support it. Use ENGINE=auto or xet.')
    if config['engine'] in {'xet', 'hf-transfer'}:
        package = 'hf-xet' if config['engine'] == 'xet' else 'hf-transfer'
        try:
            version(package)
        except PackageNotFoundError as error:
            raise RuntimeError(f'{package} is not installed in the selected download environment') from error
    return True


def relative_file(name):
    value = PurePosixPath(name)
    if not name or value.is_absolute() or '..' in value.parts or '\\' in name or ':' in name:
        raise ValueError('unsafe repository file path')
    return value.as_posix()


def copy_verified(source, local_dir, name, checks):
    if local_dir is None:
        return str(source)
    target = Path(local_dir).resolve() / relative_file(name)
    if target.resolve() == Path(source).resolve():
        return str(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep all partials/receipts outside corpus/model directories and fingerprints.
    with resumable.download_lock(target):
        if target.exists():
            resumable.verify_file(target, **checks)
        else:
            temp = target.with_name(target.name + '.download-copy')
            shutil.copyfile(source, temp)
            resumable.verify_file(temp, **checks)
            temp.replace(target)
    return str(target)


def hub_file(repo_id, filename, *, repo_type='model', revision=None, local_dir=None,
             endpoint=None, _metadata=None, **kwargs):
    config = configure_transport()
    from huggingface_hub import hf_hub_download
    if native(config):
        options = dict(repo_type=repo_type, revision=revision, **kwargs)
        if local_dir is not None:
            options['local_dir'] = local_dir
        if endpoint is not None:
            options['endpoint'] = endpoint
        return hf_hub_download(repo_id, filename, **options)
    if kwargs:
        raise ValueError('external download supports public pinned files; use ENGINE=hub for custom Hub options/authentication')
    if os.environ.get('HF_HUB_OFFLINE', '0').upper() in {'1', 'TRUE', 'YES', 'ON'}:
        raise RuntimeError('external download requires HF_HUB_OFFLINE=0 for remote integrity metadata')
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, try_to_load_from_cache
    endpoint = endpoint or config['endpoint']
    commit = revision
    if not commit or not re.fullmatch('[0-9a-f]{40}', commit):
        commit = HfApi(endpoint=endpoint).repo_info(repo_id, repo_type=repo_type, revision=revision or 'main').sha
    name = relative_file(filename)
    url = hf_hub_url(repo_id, name, repo_type=repo_type, revision=commit, endpoint=endpoint)
    if _metadata is None:
        meta = get_hf_file_metadata(url, token=False)
        if meta.commit_hash != commit:
            raise ValueError('Hub metadata commit differs from pinned revision')
        etag, size = meta.etag, meta.size
    else:
        etag, size = _metadata
    etag = (etag or '').strip('"')
    if not re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', etag) or size is None:
        raise ValueError('Hub file lacks a verifiable Git/LFS hash and size; use ENGINE=hub')
    checks = dict(sha256=etag if len(etag) == 64 else None,
                  git_sha1=etag if len(etag) == 40 else None, size=size)
    cached = try_to_load_from_cache(repo_id, name, repo_type=repo_type, revision=commit)
    if isinstance(cached, str):
        resumable.verify_file(cached, **checks)
        return copy_verified(cached, local_dir, name, checks)
    from search_comp.experiments.runtime import ROOT
    cache = Path(os.environ.get('SA_DOWNLOAD_CACHE', str(ROOT / 'artifacts/cache/downloads'))).resolve()
    folder = f'{repo_type}--{repo_id.replace("/", "--")}'
    target = cache / 'hub' / folder / commit / name
    result = resumable.download(url, target, **checks, engine=config['engine'],
                                connections=config['connections'], attempts=config['attempts'])
    return copy_verified(result, local_dir, name, checks)


def snapshot(repo_id, *, repo_type='model', revision=None, local_dir=None, endpoint=None,
             allow_patterns=None, ignore_patterns=None, **kwargs):
    config = configure_transport()
    from huggingface_hub import snapshot_download
    if native(config):
        return snapshot_download(repo_id, repo_type=repo_type, revision=revision,
            **({'local_dir': local_dir} if local_dir is not None else {}),
            **({'endpoint': endpoint} if endpoint is not None else {}),
            **({'allow_patterns': allow_patterns} if allow_patterns is not None else {}),
            **({'ignore_patterns': ignore_patterns} if ignore_patterns is not None else {}), **kwargs)
    if kwargs:
        raise ValueError('unsupported snapshot options for external engine; use ENGINE=hub')
    from huggingface_hub import HfApi
    endpoint = endpoint or config['endpoint']
    info = HfApi(endpoint=endpoint).repo_info(repo_id, repo_type=repo_type,
                    revision=revision or 'main', files_metadata=True)
    if revision and re.fullmatch('[0-9a-f]{40}', revision) and info.sha != revision:
        raise ValueError('snapshot commit changed')
    def matches(name, patterns, default):
        if patterns is None:
            return default
        patterns = [patterns] if isinstance(patterns, str) else patterns
        return any(fnmatch(name, pattern) for pattern in patterns)
    files = [f for f in info.siblings if matches(f.rfilename, allow_patterns, True)
             and not matches(f.rfilename, ignore_patterns, False)]
    if not files:
        raise ValueError('snapshot patterns match no files')
    def fetch(file):
        lfs = file.lfs or {}
        sha = (lfs.get('sha256') if isinstance(lfs, dict) else lfs.sha256) if lfs else file.blob_id
        return hub_file(repo_id, file.rfilename, repo_type=repo_type, revision=info.sha,
                        local_dir=local_dir, endpoint=endpoint, _metadata=(sha, file.size))
    results = list(ordered_files(files, fetch, config['workers']))
    if local_dir is not None:
        return str(Path(local_dir).resolve())
    # All results are under the same pinned central snapshot directory.
    result = Path(results[0])
    for _ in PurePosixPath(files[0].rfilename).parts:
        result = result.parent
    return str(result)


def hub_files(repo_id, names, **options):
    """Bounded file concurrency with deterministic result order (not snapshot expansion)."""
    config = settings()
    names = list(names)
    workers = config['workers'] if config['engine'] in {'auto', 'aria2', 'curl'} else 1
    results = ordered_files(names, lambda n: hub_file(repo_id, n, **options), workers)
    try:
        yield from zip(names, results)
    finally:
        results.close()


def url_file(url, target, md5=None):
    """Use size+HTTP validators when a publisher supplies no checksum."""
    config = settings()
    if md5:
        # A pinned publisher checksum is stronger than mutable HTTP headers and
        # avoids blocking curl/aria2 on a separate Python TLS/HEAD connection.
        return resumable.download(url, target, md5=md5, size=None, validator=dict(url=url),
            engine=config['http_engine'], connections=config['connections'], attempts=config['attempts'])
    request = urllib.request.Request(url, method='HEAD', headers={'Accept-Encoding': 'identity'})
    try:
        response = urllib.request.urlopen(request, timeout=120)
    except urllib.error.HTTPError as error:
        if error.code not in {405, 501}:
            raise
        error.close()
        response = urllib.request.urlopen(urllib.request.Request(url,
            headers={'Range': 'bytes=0-0', 'Accept-Encoding': 'identity'}), timeout=120)
    with response:
        size = response.headers.get('Content-Length')
        if response.headers.get('Content-Range'):
            size = response.headers['Content-Range'].rsplit('/', 1)[-1]
            if size == '*':
                size = None
        validator = dict(url=url, etag=response.headers.get('ETag'),
                         last_modified=response.headers.get('Last-Modified'))
    return resumable.download(url, target, md5=md5, size=int(size) if size is not None else None,
        validator=validator, engine=config['http_engine'], connections=config['connections'], attempts=config['attempts'])
