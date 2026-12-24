"""Package source, pinned inputs and verified formal artifacts."""
import argparse
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def package():
    tracked = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    tracked = [name for name in tracked if name]
    git_bundle = ROOT/'artifacts'/'task6-repo.bundle'
    subprocess.run(['git','bundle','create',str(git_bundle),'--all'],cwd=ROOT,check=True)
    release = [
        'data/source/npm.parquet', 'data/source/copper-v1.zip',
        'data/baseline/manifest.json', 'data/baseline/experiment.json',
        'data/baseline/test.gold.jsonl', 'data/baseline/test.questions.jsonl',
        'data/frozen/documents.main.jsonl','data/frozen/passages.main.jsonl',
        'data/frozen/dev.questions.jsonl','data/frozen/dev.gold.jsonl',
        'data/frozen/test.questions.jsonl','data/frozen/test.gold.jsonl',
        'data/frozen/manifest.json','data/frozen/validation.json','data/frozen/experiment.json',
        'data/frozen/test200-validation.json', 'runs/test/test200-breakdown.json',
        'runs/dev.k-grid.json','runs/test/run_manifest.json','runs/test/judge_manifest.json',
        'runs/test/direct.jsonl','runs/test/bm25.jsonl','runs/test/dense.jsonl','runs/test/hybrid.jsonl',
        'runs/test/summary.json','runs/test/per_question.jsonl','runs/test/judgments.jsonl',
        'runs/test/rejudge.jsonl','runs/test/review_queue.jsonl','runs/test/codex-review.jsonl',
        'runs/test/cases.jsonl','artifacts/task6-repo.bundle',
    ]
    destination=ROOT/'artifacts'/'task6-project.zip'
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=5) as out:
        for name in sorted(set(tracked+release)):
            source=(ROOT/name).resolve()
            assert ROOT in source.parents and source.is_file(),source
            out.write(source, f'cultural-relics-rag/{name}')
    with ZipFile(destination) as out:
        assert out.testzip() is None
        print(f'{destination} · {len(out.namelist())} files')


if __name__=='__main__':
    package()
