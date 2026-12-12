"""Persistent HTTP downloads with external curl/aria2 and verified publication."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import socket
import os
import subprocess
import time

from .assets import digest, dump


@contextmanager
def download_lock(target):
    # Atomic mkdir also works where network filesystem flock is unreliable.
    lock = target.with_name(target.name + '.download-lock')
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f'download lock exists: {lock}; check its owner.json and running jobs before removing a stale lock') from error
    try:
        dump(lock / 'owner.json', dict(pid=os.getpid(), host=socket.gethostname()))
        yield
    finally:
        (lock / 'owner.json').unlink(missing_ok=True)
        lock.rmdir()


def verify_file(filename, sha256, size):
    filename = Path(filename)
    if filename.stat().st_size != size or digest(filename) != sha256:
        raise ValueError(f'file size/SHA256 mismatch: {filename}; preserve it separately before downloading a fresh copy')
    return filename


def download(url, target, *, sha256, size, engine='auto', connections=8, attempts=5):
    """Resume only our own receipt-bound files; never adopt an unknown Xet partial."""
    if engine not in {'auto', 'aria2', 'curl'}:
        raise ValueError('ENGINE must be auto, aria2 or curl')
    if type(connections) is not int or not 1 <= connections <= 16:
        raise ValueError('CONNECTIONS must be an integer in 1..16')
    if type(attempts) is not int or attempts < 1:
        raise ValueError('ATTEMPTS must be positive')
    if type(size) is not int or size < 1 or len(sha256) != 64 or any(c not in '0123456789abcdef' for c in sha256):
        raise ValueError('expected size and SHA256 are required')
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    receipt = target.with_name(target.name + '.download.json')
    control = partial.with_name(partial.name + '.aria2')
    identity = dict(version='resumable-http-v1', sha256=sha256, size=size)
    with download_lock(target):
        if target.exists():
            verify_file(target, sha256, size)
            print(f'[download] reused verified file: {target}', flush=True)
            return target
        previous = json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else None
        if previous and any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError('download receipt identity changed; choose a new output directory')
        if (partial.exists() or control.exists()) and not previous:
            raise ValueError('untracked partial file; do not import Xet/sparse partials as HTTP downloads')
        if partial.exists() and partial.stat().st_size > size:
            raise ValueError('partial file exceeds expected size')
        if partial.exists() and partial.stat().st_size == size:
            # Aria2 may pre-size sparse files. Only the complete hash proves completion.
            if digest(partial) == sha256:
                partial.replace(target)
                control.unlink(missing_ok=True)
                return target
        resuming = partial.exists() or control.exists()
        if resuming and previous['engine'] not in {'aria2', 'curl'}:
            raise ValueError('invalid partial download engine')
        if resuming and engine != 'auto' and previous['engine'] != engine:
            raise ValueError('cannot switch engine on a partial file; aria2 pieces and curl prefixes differ')
        selected = previous['engine'] if resuming else engine
        if selected == 'auto':
            selected = 'aria2' if shutil.which('aria2c') else 'curl'
        executable = shutil.which('aria2c' if selected == 'aria2' else 'curl')
        if not executable:
            raise RuntimeError(f'{selected} is not installed; install it or choose another ENGINE before starting')
        if selected == 'aria2' and partial.exists() and partial.stat().st_size and not control.exists():
            raise ValueError('aria2 partial lacks its .aria2 control file; preserve both files for safe resumption')
        receipt_temp = receipt.with_suffix('.json.tmp')
        dump(receipt_temp, dict(identity, engine=selected, url=url))
        receipt_temp.replace(receipt)
        print(f'[download] engine={selected}; target={target}; keep .part/.aria2/.download.json for resume', flush=True)
        common = [executable]
        if selected == 'aria2':
            command = common + [
                '--continue=true', f'--max-connection-per-server={connections}', f'--split={connections}',
                '--min-split-size=4M', '--max-concurrent-downloads=1', '--file-allocation=none',
                '--auto-file-renaming=false', '--allow-overwrite=false', '--check-integrity=true',
                f'--checksum=sha-256={sha256}', f'--max-tries={attempts}', '--retry-wait=5',
                '--connect-timeout=30', '--timeout=120', '--lowest-speed-limit=1024',
                '--auto-save-interval=5', '--summary-interval=10', '--enable-color=false',
                f'--dir={target.parent}', f'--out={partial.name}', url]
            subprocess.run(command, check=True)
        else:
            # Each invocation recalculates the contiguous prefix, including after a failed try.
            for attempt in range(attempts):
                command = common + ['--fail', '--location', '--continue-at', '-',
                    '--connect-timeout', '30', '--speed-limit', '1024', '--speed-time', '120',
                    '--proto', '=http,https', '--proto-redir', '=http,https',
                    '--output', str(partial), url]
                try:
                    subprocess.run(command, check=True)
                    break
                except subprocess.CalledProcessError:
                    if attempt + 1 == attempts:
                        raise
                    print(f'[download] retry {attempt + 2}/{attempts}; retained HTTP prefix', flush=True)
                    time.sleep(5)
        verify_file(partial, sha256, size)
        partial.replace(target)
        control.unlink(missing_ok=True)
        print(f'[download] SHA256 verified: {target}', flush=True)
        return target
