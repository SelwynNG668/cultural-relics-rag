"""Build the stable corpora and freeze question sets."""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from zipfile import ZipFile

import duckdb

from .common import DATA, FROZEN, ROOT, SEED, clean, dump_json, identity, read_jsonl, sha, simplified, write_jsonl, write_text

CLASSES = {'bronzes': '铜器', 'ceramics': '陶瓷器', 'jades': '玉器', 'enamel_wares': '珐琅器'}
QUOTAS = dict(zip(CLASSES, (400, 250, 250, 100)))
COUNTS = {'dev': (12, 8, 7, 3), 'test': (40, 25, 25, 10)}
NEG = {'dev': (2, 1, 1, 1), 'test': (6, 4, 4, 1)}
SNAPSHOT_SHA = '508ad5dd661d77a8ea57adf6012328ca7cb59cbb0979914ab3fd91090905bb48'
OFFICIAL = 'https://digitalarchive.npm.gov.tw/opendata/'
UPSTREAM = 'https://huggingface.co/datasets/shunanhe/NPM-Artifact-Explanation-Benchmark'
REFUSAL = '当前知识库没有足够证据回答这个问题。'
CHUNK = 320
OVERLAP = 72
SOURCE_URL = re.compile(r'https://digitalarchive\.npm\.gov\.tw/Collection/Detail/(\d+)\?dep=([A-Z])')
REVIEW = DATA / 'review'
SOURCE = DATA / 'source' / 'npm.parquet'


def copper_pack(name):
    with ZipFile(DATA / 'source' / 'copper-v1.zip') as pack:
        entry = next(path for path in pack.namelist() if path.endswith('/' + name))
        return [json.loads(line) for line in pack.read(entry).splitlines()]


def passage(doc, identifier, field, text):
    return {
        'passage_id': f'{doc["doc_id"]}:{identifier}', 'doc_id': doc['doc_id'],
        'title': doc['title'], 'category': doc['category'], 'field': field,
        'source_url': doc['source_url'], 'text': text,
    }


def make_passages(doc):
    title = f'品名：{doc["title"]}\n文物統一編號：{doc["artifact_id"]}'
    details = [title, f'分類：{doc["museum_category"]}']
    if doc['period']:
        details.append(f'時代：{doc["period"]}')
    if doc['dimensions']:
        details.append(f'尺寸：{doc["dimensions"]}')
    meta = passage(doc, 'meta', 'meta', '\n'.join(details))
    description = doc['description']
    if not description:
        return [meta]
    if len(description) <= CHUNK:
        return [meta, passage(doc, 'desc', 'desc', f'{title}\n館藏說明：{description}')]
    parts = [meta]
    start = 0
    while start < len(description):
        end = min(start + CHUNK, len(description))
        if end < len(description):
            boundary = max(description.rfind(mark, start + CHUNK * 2 // 3, end) for mark in '。！？；')
            if boundary >= 0:
                end = boundary + 1
        key = f'desc:{len(parts):02d}'
        parts.append(passage(doc, key, 'desc', f'{title}\n館藏說明：{description[start:end]}'))
        if end == len(description):
            break
        start = end - OVERLAP
    return parts


def read_source():
    assert sha(SOURCE) == SNAPSHOT_SHA, 'Parquet fingerprint differs from the frozen source.'
    columns = ('artifact_id', 'name_zh', 'category_en', 'category_zh', 'era_zh', 'dimensions_zh',
               'gold_description_zh', 'source_record_url', 'record_hash', 'quality_flag',
               'is_duplicate_text', 'release_version')
    sql = f'SELECT {", ".join(columns)} FROM read_parquet(?) ORDER BY artifact_id, source_record_url'
    rows = duckdb.execute(sql, [str(SOURCE)]).fetchall()
    assert len(rows) == 28826 and len(set(row[0] for row in rows)) == len(rows)
    url_counts = Counter(row[7] for row in rows)
    result = []
    for aid, name, category, cat_zh, period, dimensions, desc, url, row_hash, quality, dup, rel in rows:
        match = SOURCE_URL.fullmatch(url or '')
        doc_id = f'npm-record-{row_hash}'
        if match and url_counts[url] == 1:
            number, department = match.groups()
            doc_id = f'npm-{number}' if department == 'U' else f'npm-{department.lower()}-{number}'
        result.append({
            'doc_id': doc_id, 'artifact_id': aid, 'title': clean(name), 'category': category.replace(' ', '_'),
            'museum_category': cat_zh, 'period': clean(period), 'dimensions': clean(dimensions),
            'description': clean(desc), 'source_url': url or '', 'source_hash': row_hash,
            'quality': quality, 'upstream_duplicate': dup, 'snapshot': rel,
        })
    assert len({row['doc_id'] for row in result}) == len(result)
    return result


def choose_main(docs):
    previous = {row['doc_id'] for row in copper_pack('documents.jsonl')}
    core = [row for row in docs if row['doc_id'] in previous and row['category'] == 'bronzes']
    assert len(core) == 300
    used_names = {identity(row['title']) for row in core}
    used_descriptions = {identity(row['description']) for row in core}
    used_ids = {row['doc_id'] for row in core}
    counts = Counter(row['category'] for row in core)
    candidates = sorted(docs, key=lambda row: row['doc_id'])
    random.Random(SEED).shuffle(candidates)
    for row in candidates:
        cat = row['category']
        if cat not in QUOTAS or counts[cat] >= QUOTAS[cat] or row['doc_id'] in used_ids:
            continue
        if row['quality'] != 'good' or row['upstream_duplicate'] or len(row['description']) < 35:
            continue
        if not SOURCE_URL.fullmatch(row['source_url']) or not identity(row['title']):
            continue
        title, desc = identity(row['title']), identity(row['description'])
        if title in used_names or desc in used_descriptions:
            continue
        counts[cat] += 1
        used_names.add(title)
        used_descriptions.add(desc)
        used_ids.add(row['doc_id'])
        core.append(row)
    assert counts == QUOTAS, counts
    return sorted(core, key=lambda row: row['doc_id'])


def prepare():
    full = read_source()
    main = choose_main(full)
    main_ids = {doc['doc_id'] for doc in main}
    full_passages = [p for doc in full for p in make_passages(doc)]
    write_jsonl(FROZEN / 'documents.full.jsonl', full)
    write_jsonl(FROZEN / 'documents.main.jsonl', main)
    write_jsonl(FROZEN / 'passages.full.jsonl', full_passages)
    main_passages = [row for row in full_passages if row['doc_id'] in main_ids]
    write_jsonl(FROZEN / 'passages.main.jsonl', main_passages)
    for cat, label in CLASSES.items():
        if cat == 'bronzes':
            continue
        rows = [row for row in main if row['category'] == cat and 38 <= len(row['description']) <= CHUNK]
        random.Random(f'{SEED}/{cat}/review').shuffle(rows)
        write_text(REVIEW / f'{cat}.txt', '\n'.join(
            f"{r['doc_id']} {r['title']} [{r['period']}] {r['dimensions']} | {r['description']}" for r in rows
        ) + '\n')
    print('Quotas:', Counter(row['category'] for row in main), 'full category counts:',
          Counter(row['category'] for row in full), 'passages:', len(main_passages), len(full_passages))


def make_qa(split, category, question, reference, kind, ids=(), related=(), reason=None):
    return {'split': split, 'category': category, 'kind': kind, 'question': question,
            'reference_answer': reference, 'answerable': bool(ids),
            'evidence_groups': [[identifier] for identifier in ids],
            'related_doc_ids': list(related), 'reason': reason}


def reused_copper(passages, dev_or_test):
    labels = copper_pack('dev.jsonl' if dev_or_test == 'dev' else 'gold/test.jsonl')
    eligible = [r for r in labels if r['answerable'] and all(
        ref['passage_id'] in passages for ref in r['evidence'])]
    # Preserve several question types in both sets, with the previous split unchanged.
    groups = defaultdict(list)
    for row in eligible:
        groups[row['type']].append(row)
    rng = random.Random(f'{SEED}:bronzes:{dev_or_test}')
    for rows in groups.values():
        rng.shuffle(rows)
    ordered_types = sorted(groups)
    target = COUNTS[dev_or_test][0] - NEG[dev_or_test][0]
    result = []
    while len(result) < target:
        for kind in ordered_types:
            if not groups[kind]:
                continue
            row = groups[kind].pop()
            ids = [ref['passage_id'] for ref in row['evidence']]
            q = make_qa(dev_or_test, 'bronzes', row['question'], row['reference_answer'], kind, ids)
            if row['question_id'] == 'test-052':
                q['question'] = '明代那件蟾蜍砚滴的口径达到 1 公分了吗？'
            q['reused_from'] = row['question_id']
            result.append(q)
            if len(result) == target:
                break
        else:
            assert any(groups.values()) or len(result) == target
    return result


def load_new(passages, docs):
    result = []
    for line in (ROOT / 'annotations' / 'hand-authored.tsv').read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        split, cat, kind, refs, question, answer = line.split('|')
        ids = refs.split(',')
        if kind == '缺项':
            assert ids and all(doc_id in docs for doc_id in ids), line
            result.append(make_qa(split, cat, question, REFUSAL, kind, related=ids, reason=answer))
        elif kind == '库外':
            result.append(make_qa(split, cat, question, REFUSAL, kind, reason=answer))
        else:
            assert all(identifier in passages for identifier in ids), line
            result.append(make_qa(split, cat, question, answer, kind, ids))
    return result


def supplement_structured(records, docs):
    counts = Counter((row['split'], row['category']) for row in records)
    used = {pid.rsplit(':', 1)[0] for row in records for group in row['evidence_groups'] for pid in group}
    used.update(doc_id for row in records for doc_id in row['related_doc_ids'])
    names = Counter(identity(row['title']) for row in docs.values())
    pool = sorted(docs.values(), key=lambda row: row['doc_id'])
    random.Random(f'{SEED}/metadata').shuffle(pool)
    for split, quotas in COUNTS.items():
        for cat, target in zip(CLASSES, quotas):
            if cat == 'bronzes':
                continue
            candidates = [row for row in pool if row['category'] == cat and row['doc_id'] not in used
                          and names[identity(row['title'])] == 1 and row['period'] and row['dimensions']
                          and not re.search(r'待訂|待定|不詳|[\[\]□?]', row['period'] + row['title'])
                          and re.search(r'\d', row['dimensions'])]
            missing = target - counts[split, cat]
            assert 0 <= missing <= len(candidates), (cat, split, missing)
            for idx, doc in enumerate(candidates[:missing]):
                title = simplified(doc['title'])
                era = simplified(doc['period'])
                dims = simplified(doc['dimensions'])
                # Skip edition or material assumptions. The fields are quoted as catalog values.
                if idx % 3 == 0:
                    question, answer, kind = (f'按馆藏登记，「{title}」的尺寸是怎么写的？', dims, '尺寸')
                elif idx % 3 == 1:
                    question, answer, kind = (f'「{title}」在馆藏目录里被归到什么年代？', era, '年代')
                else:
                    question, answer, kind = (f'「{title}」的年代和尺寸各是怎样登记的？', f'{era}。{dims}', '年代与尺寸')
                records.append(make_qa(split, cat, question, answer, kind, [doc['doc_id'] + ':meta']))
                used.add(doc['doc_id'])


def freeze():
    docs = {r['doc_id']: r for r in read_jsonl(FROZEN / 'documents.main.jsonl')}
    passages = {r['passage_id']: r for r in read_jsonl(FROZEN / 'passages.main.jsonl')}
    records = reused_copper(passages, 'dev') + reused_copper(passages, 'test')
    records += load_new(passages, docs)
    supplement_structured(records, docs)
    counts = Counter((r['split'], r['category'], r['answerable']) for r in records)
    seen_questions, used_by = set(), {}
    for row in records:
        question = identity(row['question'])
        assert question and question not in seen_questions, row
        seen_questions.add(question)
        targets = set(row['related_doc_ids'])
        for group in row['evidence_groups']:
            targets.update(passages[identifier]['doc_id'] for identifier in group)
        for doc_id in targets:
            assert not used_by.get(doc_id) or used_by[doc_id] == row['split'], (doc_id, used_by[doc_id], row)
            assert docs[doc_id]['category'] == row['category'], row
            used_by[doc_id] = row['split']
    for split, totals in COUNTS.items():
        for cat, total, negative in zip(CLASSES, totals, NEG[split]):
            assert counts[split, cat, True] == total - negative and counts[split, cat, False] == negative, counts
        selected = [row for row in records if row['split'] == split]
        random.Random(f'{SEED}:shuffle:{split}').shuffle(selected)
        for idx, row in enumerate(selected, 1):
            row['question_id'] = f'{split}-{idx:03d}'
        write_jsonl(FROZEN / f'{split}.questions.jsonl', (
            {'question_id': row['question_id'], 'question': row['question']} for row in selected
        ))
        write_jsonl(FROZEN / f'{split}.gold.jsonl', selected)
    dump_json(FROZEN / 'manifest.json', {
        'source_sha256': SNAPSHOT_SHA, 'source': UPSTREAM, 'original_source': OFFICIAL,
        'license': '上游整理版 CC BY-NC 4.0。国立故宫博物院原馆藏文字 CC BY 4.0。',
        'seed': SEED, 'chunk': {'characters': CHUNK, 'overlap': OVERLAP},
        'main_quotas': QUOTAS, 'splits': COUNTS, 'unanswerable': NEG,
        'file_sha256': {path.name: sha(path) for path in sorted(FROZEN.glob('*.jsonl'))},
        'annotations': 'Codex逐题编写或由结构化元数据生成。人工核验未进行。',
    })
    print('data frozen:', {str(k): v for k, v in counts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['prepare', 'freeze'])
    operation = parser.parse_args().operation
    if operation == 'prepare':
        prepare()
    else:
        freeze()


if __name__ == '__main__':
    main()
