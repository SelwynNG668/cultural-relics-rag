"""Fetch pinned safetensors snapshots, with resumable downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen

MODELS = {
    'generator': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'),
    'judge': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28'),
    'embedding': ('BAAI/bge-small-zh-v1.5', '7999e1d3359715c523056ef9478215996d62a620'),
}
ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(16 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(endpoint, repo, revision, dest, item):
    path = dest / item['path']
    size = item['size']
    digest = item.get('lfs', {}).get('oid')
    if path.is_file() and path.stat().st_size == size:
        return
    url = f'{endpoint}/{repo}/resolve/{revision}/{quote(path.name)}'
    partial = path.with_name(path.name + '.part')
    count = partial.stat().st_size if partial.exists() else 0
    if count < size:
        if count:
            # Use a size-specific URL so a CDN's cached Range response cannot be reused.
            url += f'?resume={count}'
        subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                        '--retry', '3', '--retry-all-errors', '--connect-timeout', '12',
                        '--speed-limit', '10000', '--speed-time', '45',
                        '--continue-at', '-', '--output', str(partial), url], check=True)
    if partial.stat().st_size != size or digest and sha256(partial) != digest:
        raise RuntimeError(f'Invalid model file {repo}/{path.name}')
    partial.replace(path)
    print(f'{repo} {path.name} {size}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roles', nargs='+', choices=list(MODELS))
    args = parser.parse_args()
    endpoint = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = []
        for role in args.roles:
            repo, revision = MODELS[role]
            dest = ROOT / 'models' / role
            dest.mkdir(exist_ok=True, parents=True)
            with urlopen(f'{endpoint}/api/models/{repo}/tree/{revision}?recursive=false&expand=false', timeout=40) as response:
                items = json.load(response)
            selected = [i for i in items if i['type'] == 'file' and (
                i['path'].endswith(('.json','.safetensors', '.txt')) or i['path'] == 'LICENSE')]
            jobs.extend(pool.submit(fetch_file, endpoint, repo, revision, dest, item) for item in selected)
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
