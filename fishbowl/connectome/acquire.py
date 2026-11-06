"""Download the two v783 files into data/raw, once, verified by Zenodo's MD5.

A file already present with the published size and MD5 is left alone. A file
present but different is reported and NOT overwritten (move it away yourself
if you mean to replace it). Downloads go to <name>.part and are renamed only
after the MD5 matches."""
import hashlib
import json
import os
import sys
import time
import urllib.request

from .provenance import ANNOTATIONS, DATASET, FILES, URL


def md5_of(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def _fetch(url, dest, size):
    part = dest + '.part'
    h = hashlib.md5()
    got, last = 0, 0.0
    req = urllib.request.Request(url, headers={'User-Agent': 'connectome-organism/0.1'})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, 'wb') as out:
        for block in iter(lambda: r.read(1 << 20), b''):
            out.write(block)
            h.update(block)
            got += len(block)
            if time.time() - last > 5:
                last = time.time()
                print(f'  {got / 1e6:8.1f} / {size / 1e6:.1f} MB', flush=True)
    return part, got, h.hexdigest()


def git_blob_sha1(path):
    """GitHub's content hash: sha1(b'blob <size>\\0' + content)."""
    h = hashlib.sha1(f'blob {os.path.getsize(path)}\0'.encode())
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def _annotations(raw_dir):
    a = ANNOTATIONS
    dest = os.path.join(raw_dir, a['name'])
    if os.path.exists(dest):
        have = git_blob_sha1(dest)
        if have == a['git_blob_sha1']:
            print(f"{a['name']}: present and verified ({a['release']}), not downloading")
            return True
        print(f"{a['name']}: PRESENT BUT DIFFERENT (blob {have}); left as is", file=sys.stderr)
        return False
    print(f"{a['name']}: downloading {a['bytes'] / 1e6:.1f} MB ({a['release']}) from {a['url']}")
    try:
        part, got, _ = _fetch(a['url'], dest, a['bytes'])
    except Exception as exc:
        print(f"{a['name']}: download FAILED: {exc}", file=sys.stderr)
        return False
    have = git_blob_sha1(part)
    if got != a['bytes'] or have != a['git_blob_sha1']:
        print(f"{a['name']}: VERIFICATION FAILED (blob {have}); kept as {part}", file=sys.stderr)
        return False
    os.replace(part, dest)
    print(f"{a['name']}: downloaded and verified (git blob {have})")
    return True


def download(raw_dir, meta_dir):
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    ok = True
    for name, (size, md5) in FILES.items():
        dest = os.path.join(raw_dir, name)
        if os.path.exists(dest):
            have = md5_of(dest)
            if have == md5:
                print(f'{name}: present and verified (md5 {md5}), not downloading')
                continue
            print(f'{name}: PRESENT BUT DIFFERENT (md5 {have}, expected {md5}); '
                  f'left as is -- move it away to download again', file=sys.stderr)
            ok = False
            continue
        url = URL.format(name=name)
        print(f'{name}: downloading {size / 1e6:.1f} MB from {url}')
        try:
            part, got, have = _fetch(url, dest, size)
        except Exception as exc:
            print(f'{name}: download FAILED: {exc}', file=sys.stderr)
            ok = False
            continue
        if got != size or have != md5:
            print(f'{name}: VERIFICATION FAILED (got {got} bytes, md5 {have}; expected '
                  f'{size} bytes, md5 {md5}); kept as {part}', file=sys.stderr)
            ok = False
            continue
        os.replace(part, dest)
        print(f'{name}: downloaded and verified (md5 {md5})')
    ok = _annotations(raw_dir) and ok
    with open(os.path.join(meta_dir, 'provenance.json'), 'w') as f:
        json.dump({'dataset': DATASET, 'annotations': ANNOTATIONS,
                   'files': {n: {'bytes': s, 'md5': m, 'url': URL.format(name=n)}
                             for n, (s, m) in FILES.items()}}, f, indent=2)
    return ok
