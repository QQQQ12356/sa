"""Shared download policy across public snapshots, native Xet and official URLs."""
import hashlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from search_comp.offline import downloads, resumable
from search_comp.experiments import runtime
from test_resumable_download import server

COMMIT = 'c' * 40


@pytest.fixture
def external(tmp_path, monkeypatch):
    monkeypatch.setenv('SA_DOWNLOAD_ENGINE', 'curl')
    monkeypatch.setenv('SA_DOWNLOAD_ATTEMPTS', '1')
    monkeypatch.setenv('HF_HUB_OFFLINE', '0')
    monkeypatch.setenv('SA_DOWNLOAD_ENDPOINT', 'https://mirror.example')
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    def fail(*args, **kwargs): raise AssertionError('must not use native file transfer')
    state = dict(cached=None, etag=None, size=None, url=None)
    def metadata(url, token):
        assert token is False
        return SimpleNamespace(commit_hash=COMMIT, etag=state['etag'], size=state['size'])
    module = SimpleNamespace(hf_hub_download=fail, snapshot_download=fail,
        HfApi=lambda **kw: SimpleNamespace(repo_info=lambda *a, **k: state['info']),
        get_hf_file_metadata=metadata, hf_hub_url=lambda *a, **kw: state['url'],
        try_to_load_from_cache=lambda *a, **kw: state['cached'])
    monkeypatch.setitem(sys.modules, 'huggingface_hub', module)
    return state


def git_hash(body):
    return hashlib.sha1(f'blob {len(body)}\0'.encode() + body).hexdigest()


@pytest.mark.skipif(not __import__('shutil').which('curl'), reason='curl required')
@pytest.mark.parametrize('kind', ['lfs', 'git'])
def test_hub_shard_real_resume_and_clean_materialization(tmp_path, external, kind):
    body = bytes(range(256)) * 1024
    external.update(etag=hashlib.sha256(body).hexdigest() if kind == 'lfs' else git_hash(body), size=len(body))
    local = tmp_path / 'raw'
    with server(body) as (url, state):
        external['url'] = url
        options = dict(repo_type='dataset', revision=COMMIT, local_dir=local)
        with pytest.raises(subprocess.CalledProcessError):
            downloads.hub_file('publisher/corpus', 'data/train.parquet', **options)
        assert not (local / 'data/train.parquet').exists()
        state['interrupt'] = False
        result = downloads.hub_file('publisher/corpus', 'data/train.parquet', **options)
        assert Path(result).read_bytes() == body
        assert [p.relative_to(local).as_posix() for p in local.rglob('*') if p.is_file()] == ['data/train.parquet']
        downloads.hub_file('publisher/corpus', 'data/train.parquet', **options)
        assert state['ranges'] == [None, f'bytes={len(body)//2}-']
        external['etag'] = 'a' * len(external['etag'])
        with pytest.raises(ValueError, match='identity changed'):
            downloads.hub_file('publisher/corpus', 'data/train.parquet', **options)


def test_complete_native_cache_reused_and_corruption_rejected(tmp_path, external):
    cached = tmp_path / 'cached-file'
    cached.write_bytes(b'cached bytes')
    external.update(cached=str(cached), etag=git_hash(cached.read_bytes()), size=cached.stat().st_size)
    assert downloads.hub_file('org/data', 'README.md', revision=COMMIT) == str(cached)
    cached.write_bytes(b'changed data')
    with pytest.raises(ValueError, match='Git SHA1 mismatch'):
        downloads.hub_file('org/data', 'README.md', revision=COMMIT)


def test_snapshot_pins_patterns_and_handles_lfs_and_git(tmp_path, external, monkeypatch):
    body = b'snapshot'
    external['info'] = SimpleNamespace(sha=COMMIT, siblings=[
        SimpleNamespace(rfilename='data/one.parquet', lfs=dict(sha256=hashlib.sha256(body).hexdigest()), blob_id=None, size=len(body)),
        SimpleNamespace(rfilename='data/two.parquet', lfs=None, blob_id=git_hash(body), size=len(body)),
        SimpleNamespace(rfilename='ignored.txt', lfs=None, blob_id=git_hash(body), size=len(body))])
    calls = []
    def fetch(url, target, **checks):
        calls.append(checks)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        resumable.verify_file(target, checks['sha256'], checks['size'], git_sha1=checks['git_sha1'])
        return target
    monkeypatch.setattr(downloads.resumable, 'download', fetch)
    output = tmp_path / 'model'
    result = downloads.snapshot('org/model', revision=COMMIT, local_dir=output, allow_patterns=['data/*'])
    assert Path(result) == output
    assert sorted(p.name for p in output.rglob('*') if p.is_file()) == ['one.parquet', 'two.parquet']
    assert len(calls) == 2 and any(c['git_sha1'] for c in calls) and any(c['sha256'] for c in calls)
    with pytest.raises(ValueError, match='no files'):
        downloads.snapshot('org/model', revision=COMMIT, allow_patterns=['missing/*'])


@pytest.mark.parametrize('mode', ['hub', 'xet', 'hf-transfer'])
def test_native_modes_preserve_options_and_set_flags(monkeypatch, mode):
    monkeypatch.setenv('SA_DOWNLOAD_ENGINE', mode)
    monkeypatch.setenv('HF_HUB_DISABLE_XET', '0')
    monkeypatch.setenv('HF_HUB_ENABLE_HF_TRANSFER', '0')
    monkeypatch.setattr(downloads, 'version', lambda _: '0.34.4')
    calls = []
    def native(*args, **kwargs):
        calls.append((args, kwargs))
        return '/native/cached'
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=native, snapshot_download=native))
    assert downloads.hub_file('org/data', 'file', revision=COMMIT, token=True) == '/native/cached'
    assert calls[-1][1]['token'] is True
    downloads.snapshot('org/data', revision=COMMIT, allow_patterns=['data/*'])
    assert calls[-1][1]['allow_patterns'] == ['data/*']
    if mode == 'xet':
        assert __import__('os').environ['HF_HUB_DISABLE_XET'] == '0'
    elif mode == 'hf-transfer':
        assert __import__('os').environ['HF_HUB_ENABLE_HF_TRANSFER'] == '1'


def test_hf_transfer_on_current_hub_is_explicit_error(monkeypatch):
    monkeypatch.setattr(downloads, 'version', lambda _: '1.31.0')
    with pytest.raises(RuntimeError, match='separate huggingface-hub 0.x'):
        downloads.native(dict(engine='hf-transfer'))


@pytest.mark.skipif(not __import__('shutil').which('curl'), reason='curl required')
def test_official_url_resume_validators_and_completion_hash(tmp_path, monkeypatch):
    monkeypatch.setenv('SA_DOWNLOAD_HTTP_ENGINE', 'curl')
    monkeypatch.setenv('SA_DOWNLOAD_ATTEMPTS', '1')
    body = bytes(range(256)) * 1024
    target = tmp_path / 'official.tar.gz'
    with server(body) as (url, state):
        with pytest.raises(subprocess.CalledProcessError):
            downloads.url_file(url, target)
        state['etag'] = '"changed-resource"'
        with pytest.raises(ValueError, match='identity changed'):
            downloads.url_file(url, target)
        state.update(interrupt=False, etag='"fixed-resource"')
        assert downloads.url_file(url, target).read_bytes() == body
        target.write_bytes(b'corrupt')
        with pytest.raises(ValueError, match='SHA256 mismatch'):
            downloads.url_file(url, target)


@pytest.mark.skipif(not __import__('shutil').which('curl'), reason='curl required')
def test_pinned_md5_url_resumes_without_head_request(tmp_path, monkeypatch):
    monkeypatch.setenv('SA_DOWNLOAD_HTTP_ENGINE', 'curl')
    monkeypatch.setenv('SA_DOWNLOAD_ATTEMPTS', '1')
    monkeypatch.setattr(downloads.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('HEAD not needed for pinned MD5'))
    body = bytes(range(256)) * 1024
    target = tmp_path / 'official.tar.bz2'
    checksum = hashlib.md5(body).hexdigest()
    with server(body) as (url, state):
        with pytest.raises(subprocess.CalledProcessError):
            downloads.url_file(url, target, checksum)
        state['interrupt'] = False
        assert downloads.url_file(url, target, checksum).read_bytes() == body


def test_path_traversal_and_offline_are_rejected(external, monkeypatch):
    with pytest.raises(ValueError, match='unsafe repository'):
        downloads.hub_file('org/model', '../escape', revision=COMMIT)
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    with pytest.raises(RuntimeError, match='HF_HUB_OFFLINE=0'):
        downloads.hub_file('org/model', 'file', revision=COMMIT)


def test_failed_first_shard_does_not_queue_remaining_dataset():
    seen = []
    def fetch(index):
        seen.append(index)
        if index == 0:
            raise RuntimeError('first shard failed')
        return index
    with pytest.raises(RuntimeError, match='first shard failed'):
        list(downloads.ordered_files(range(287), fetch, 2))
    assert set(seen) <= {0, 1}


def test_shared_shell_settings_override_without_python_import():
    import os
    import shutil
    shell = shutil.which('bash')
    git_bash = Path('C:/Program Files/Git/bin/bash.exe')
    if os.name == 'nt':
        shell = str(git_bash) if git_bash.exists() else None
    if not shell:
        pytest.skip('bash required')
    environment = dict(os.environ, SA_DOWNLOAD_ENGINE='xet', HF_HUB_DISABLE_XET='1',
                       SA_DOWNLOAD_ENDPOINT='https://mirror.example', HF_ENDPOINT='https://huggingface.co',
                       HF_XET_HIGH_PERFORMANCE='1')
    result = subprocess.run([shell, '-c', 'source scripts/lib/download.sh; printf "%s\\n" "$HF_ENDPOINT" "$HF_HUB_DISABLE_XET" "$HF_XET_HIGH_PERFORMANCE"'],
                            env=environment, text=True, capture_output=True, check=True)
    assert result.stdout.splitlines() == ['https://mirror.example', '0', '1']
