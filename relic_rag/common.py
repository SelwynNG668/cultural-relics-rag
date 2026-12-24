import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from opencc import OpenCC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FROZEN = DATA / 'frozen'
RUNS = ROOT / 'runs'
SEED = 20261202
METHODS = ('direct', 'bm25', 'dense', 'hybrid')
T2S = OpenCC('t2s')
SPACE = re.compile(r'\s+')


def clean(value):
    return SPACE.sub(' ', (value or '').strip())


def simplified(text):
    return T2S.convert(text)


def identity(text):
    return re.sub(r'[\W_]+', '', simplified(text)).lower()


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        stream.write(content)
    os.replace(stream.name, path)


def dump_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path, rows):
    write_text(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()
