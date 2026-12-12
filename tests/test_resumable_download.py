"""Real curl Range resumption and strict receipt/checksum boundaries."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from search_comp.offline import resumable, wiki18, qa
from search_comp.offline.assets import dump
from search_comp.data.qa_registry import CORPUS_FILE
from search_comp.experiments.shell_config import launcher_defaults
from test_qa_datasets import environment


@contextmanager
def server(body):
    state = dict(interrupt=True, ranges=[], ignore_range=False)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_HEAD(self):
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('ETag', state.get('etag', '"fixed-resource"'))
            self.end_headers()
        def do_GET(self):
            value = self.headers.get('Range')
            state['ranges'].append(value)
            offset = int(value.split('=')[1].split('-')[0]) if value else 0
            if state['ignore_range']:
                offset = 0
            self.send_response(206 if offset else 200)
            self.send_header('Content-Length', str(len(body) - offset))
            if offset:
                self.send_header('Content-Range', f'bytes {offset}-{len(body)-1}/{len(body)}')
            self.end_headers()
            end = len(body) // 2 if state['interrupt'] else len(body)
            self.wfile.write(body[offset:end])
            self.wfile.flush()
            self.close_connection = True
    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{http.server_port}/resource', state
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


@pytest.mark.skipif(not shutil.which('curl'), reason='curl executable required')
@pytest.mark.parametrize('ignore_range', [False, True])
def test_real_curl_retains_prefix_and_resumes_with_range(tmp_path, ignore_range):
    body = bytes(range(256)) * 1024
    settings = dict(sha256=hashlib.sha256(body).hexdigest(), size=len(body), engine='curl', attempts=1)
    target = tmp_path / 'corpus.zip'
    partial = target.with_name('corpus.zip.part')
    with server(body) as (url, state):
        with pytest.raises(subprocess.CalledProcessError):
            resumable.download(url, target, **settings)
        assert not target.exists() and partial.read_bytes() == body[:len(body)//2]
        assert not target.with_name(target.name + '.download-lock').exists()
        state.update(interrupt=False, ignore_range=ignore_range)
        if ignore_range:
            with pytest.raises(subprocess.CalledProcessError):
                resumable.download(url, target, **settings)
            assert not target.exists() and partial.read_bytes() == body[:len(body)//2]
        else:
            resumable.download(url, target, **settings)
            assert target.read_bytes() == body and not partial.exists()
            # Completed file is reused without contacting even a broken URL.
            resumable.download(url + '/does-not-exist', target, **settings)
        assert state['ranges'] == [None, f'bytes={len(body)//2}-']


def test_aria2_options_preserve_piece_state_and_auto_engine(tmp_path, monkeypatch):
    body = b'fixed corpus'
    sha = hashlib.sha256(body).hexdigest()
    target = tmp_path / 'corpus.zip'
    partial = target.with_name(target.name + '.part')
    control = partial.with_name(partial.name + '.aria2')
    monkeypatch.setattr(resumable.shutil, 'which', lambda name: '/bin/' + name)
    commands = []
    def run(command, check):
        assert check
        commands.append(command)
        if len(commands) == 1:
            partial.write_bytes(b'half')
            control.write_bytes(b'piece bitmap')
            raise subprocess.CalledProcessError(1, command)
        assert control.read_bytes() == b'piece bitmap'
        partial.write_bytes(body)
    monkeypatch.setattr(resumable.subprocess, 'run', run)
    options = dict(sha256=sha, size=len(body), connections=8, attempts=2)
    with pytest.raises(subprocess.CalledProcessError):
        resumable.download('https://source/a', target, **options)
    with pytest.raises(ValueError, match='cannot switch engine'):
        resumable.download('https://source/a', target, engine='curl', **options)
    resumable.download('https://mirror/a', target, **options)
    assert target.read_bytes() == body and not control.exists()
    assert '--continue=true' in commands[1]
    assert '--split=8' in commands[1] and '--max-connection-per-server=8' in commands[1]
    assert f'--checksum=sha-256={sha}' in commands[1]


def test_untracked_xet_partial_and_changed_identity_are_rejected(tmp_path):
    target = tmp_path / 'corpus.zip'
    partial = target.with_name(target.name + '.part')
    partial.write_bytes(b'unknown data')
    settings = dict(sha256='a'*64, size=100)
    with pytest.raises(ValueError, match='untracked partial'):
        resumable.download('https://source/a', target, **settings)
    dump(target.with_name(target.name + '.download.json'),
         dict(version='resumable-http-v1', sha256='b'*64, size=100, engine='curl'))
    with pytest.raises(ValueError, match='identity changed'):
        resumable.download('https://source/a', target, **settings)


def test_hash_mismatch_never_publishes_and_lock_excludes_other_writer(tmp_path, monkeypatch):
    target = tmp_path / 'corpus.zip'
    partial = target.with_name(target.name + '.part')
    monkeypatch.setattr(resumable.shutil, 'which', lambda _: '/bin/curl')
    def run(*args, **kwargs): partial.write_bytes(b'wrong bytes')
    monkeypatch.setattr(resumable.subprocess, 'run', run)
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        resumable.download('https://source/a', target, sha256='a'*64, size=11, engine='curl')
    assert not target.exists() and partial.exists()
    with resumable.download_lock(target):
        with pytest.raises(RuntimeError, match='download lock exists'):
            resumable.download('https://source/a', target, sha256='a'*64, size=11)


def test_local_wiki_import_is_hash_verified_and_skips_hub_transfer(environment, monkeypatch):
    dataset, root = environment
    manifest = qa.verify_download(root, dataset, 'corpus')
    filename = Path(manifest['files'][CORPUS_FILE]['path'])
    monkeypatch.setattr(wiki18, 'SIZE', filename.stat().st_size)
    monkeypatch.setattr(wiki18, 'SHA256', manifest['files'][CORPUS_FILE]['sha256'])
    (root / 'raw/corpus.manifest.json').unlink()
    import huggingface_hub
    def fail(*a, **kw): raise AssertionError('must not transfer local corpus')
    monkeypatch.setattr(huggingface_hub, 'hf_hub_download', fail)
    result = qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w', corpus_path=filename)
    assert result['files'] == manifest['files']
    assert qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w', corpus_path=filename) == result
    with pytest.raises(ValueError, match='path changed'):
        qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w', corpus_path=filename.parent/'different.zip')
    (root / 'raw/corpus.manifest.json').unlink()
    monkeypatch.setattr(wiki18, 'SHA256', '0'*64)
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w', corpus_path=filename)
    assert not (root / 'raw/corpus.manifest.json').exists()


def test_launcher_defaults_and_completed_hub_cache_reuse(tmp_path, monkeypatch):
    from search_comp.experiments import runtime
    script = Path('scripts/data/py/02_download_wiki18.py')
    schema = runpy.run_path(str(script), run_name='inspect')['SCHEMA']
    defaults = launcher_defaults(script.parent.parent/'sh/02_download_wiki18.sh', schema)
    assert defaults['ENGINE'] == 'auto' and defaults['CONNECTIONS'] == 8
    monkeypatch.setattr(runtime, 'configure', lambda _: None)
    cache = tmp_path / 'hub-cache.zip'
    cache.write_bytes(b'complete cached bytes')
    monkeypatch.setattr(wiki18, 'SIZE', cache.stat().st_size)
    monkeypatch.setattr(wiki18, 'SHA256', hashlib.sha256(cache.read_bytes()).hexdigest())
    def lookup(repo, filename, **options):
        assert filename == CORPUS_FILE and options['revision'] == wiki18.REVISION
        return str(cache)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(try_to_load_from_cache=lookup))
    def fail(*args, **kwargs): raise AssertionError('must reuse verified cache')
    monkeypatch.setattr(wiki18, 'download', fail)
    settings = dict(output_dir=tmp_path/'output', engine='auto', connections=8, attempts=2,
                    endpoint='https://huggingface.co', environment={})
    assert wiki18.download_wiki18(**settings) == cache
    with pytest.raises(ValueError, match='HTTPS origin'):
        wiki18.download_wiki18(**dict(settings, endpoint='https://user:secret@host'))


def test_main_qa_reuses_standalone_wiki_cache(environment, tmp_path, monkeypatch):
    from search_comp.experiments import runtime
    dataset, root = environment
    old = qa.verify_download(root, dataset, 'corpus')
    original = Path(old['files'][CORPUS_FILE]['path'])
    monkeypatch.setattr(wiki18, 'SIZE', original.stat().st_size)
    monkeypatch.setattr(wiki18, 'SHA256', old['files'][CORPUS_FILE]['sha256'])
    monkeypatch.setattr(runtime, 'ROOT', tmp_path)
    cached = tmp_path / 'artifacts/cache/qa-evidence/wiki18_100w_bcafb8dd/wiki18_100w.zip'
    cached.parent.mkdir(parents=True)
    shutil.copyfile(original, cached)
    monkeypatch.setattr(sys.modules['huggingface_hub'], 'try_to_load_from_cache', lambda *a, **kw: None, raising=False)
    monkeypatch.setenv('SA_DOWNLOAD_ENGINE', 'auto')
    (root / 'raw/corpus.manifest.json').unlink()
    result = qa.download(root, dataset, 'corpus', corpus_source='wiki18_100w')
    assert result['files'][CORPUS_FILE]['path'] == str(cached.resolve())
    assert result['files'][CORPUS_FILE]['sha256'] == old['files'][CORPUS_FILE]['sha256']
