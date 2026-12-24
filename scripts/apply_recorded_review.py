"""Apply the published review to provably identical scored questions and outputs."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    rows = []
    with path.open() as source:
        for line in source:
            item = json.loads(line)
            item.pop('retrieval_ms', None)
            item.pop('generation_ms', None)
            rows.append(item)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def main():
    results = ROOT / 'results'
    manifest = json.loads((results / 'review-input-fingerprints.json').read_text())
    differences = [name for name, digest in manifest.items()
                   if fingerprint(ROOT / name) != digest]
    if differences:
        raise SystemExit(f'记录的复核只适用于同一题目和答案。检测到差异 {differences}')
    copyfile(results / 'codex-test-review.jsonl', ROOT / 'runs/test/codex-review.jsonl')


if __name__ == '__main__':
    main()
