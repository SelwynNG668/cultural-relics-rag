"""Check counts, source evidence, split isolation and missing-data anchors."""
import json
import re
from collections import Counter

from .common import FROZEN, dump_json, identity, read_jsonl, sha
from .data import CLASSES, COUNTS, NEG, QUOTAS, SOURCE_URL

MISSING_TERMS = {
    'npm-53436':['出土','遗址','发掘'],
    'npm-48014':['展厅','展出','展柜'],
    'npm-197':['公元前','西元前','某年','年铸'],
    'npm-2782':['地下','深度','地层','埋藏','米深'],
    'npm-9316':['修复','换上','补配','更换'],
    'npm-62136':['珍珠径','毫米','珍珠直径'],
    'npm-2836':['锡','合金','含量','检测'],
    'npm-14903':['重量','公克','公斤','千克','斤'],
    'npm-20252':['重量','公克','公斤','克重','斤'],
    'npm-21322':['摄氏','温度','烧成度数'],
    'npm-60966':['画工','匠名','所绘','署名'],
    'npm-20047':['修复','修护','修补'],
    'npm-1121':['入藏','入院','归馆','捐赠'],
    'npm-53518':['遗址','出土','墓地','发掘'],
    'npm-52694':['矿床','矿区','矿源','玉矿','产自'],
    'npm-53194':['成交','拍卖','交易','购入价'],
    'npm-53504':['重量','公克','公斤','克重','斤'],
    'npm-50545':['捐赠','捐献','捐者','受赠'],
    'npm-61786':['下令','奉旨','敕造','工匠'],
    'npm-54868':['修复','修护','修补'],
}


def validate():
    manifest = json.loads((FROZEN/'manifest.json').read_text())
    for name, fingerprint in manifest['file_sha256'].items():
        assert sha(FROZEN / name) == fingerprint, name
    extended = manifest.get('evaluation_edition') == 'test200'
    full_docs = read_jsonl(FROZEN/'documents.full.jsonl')
    main = {r['doc_id']:r for r in read_jsonl(FROZEN/'documents.main.jsonl')}
    full_passages = read_jsonl(FROZEN/'passages.full.jsonl')
    main_passages = read_jsonl(FROZEN/'passages.main.jsonl')
    full = {row['passage_id']:row for row in full_passages}
    by_id = {row['passage_id']:row for row in main_passages}
    assert len(full_docs) == len({r['doc_id'] for r in full_docs}) == 28826
    assert len({r['category'] for r in full_docs}) == 12
    assert len(main) == 1000 and all(SOURCE_URL.fullmatch(r['source_url']) for r in main.values())
    assert Counter(r['category'] for r in main.values()) == QUOTAS
    assert len(full) == len(full_passages) and len(by_id) == len(main_passages)
    assert all(full[k] == v for k, v in by_id.items())
    splits = {split: read_jsonl(FROZEN/f'{split}.gold.jsonl') for split in ('dev', 'test')}
    expected_counts, expected_neg = dict(COUNTS), dict(NEG)
    extension_audit = {}
    if extended:
        from scripts.extend_test import ADDITION, BASELINE, NEG_ADDITION, extend_questions

        original = read_jsonl(BASELINE/'test.gold.jsonl')
        assert sha(BASELINE/'test.gold.jsonl') == manifest['preserved_original_test_sha256']
        assert sha(BASELINE/'manifest.json') == manifest['previous_test_manifest_sha256']
        prior = json.loads((BASELINE/'manifest.json').read_text())
        for name in ('documents.full.jsonl', 'documents.main.jsonl', 'passages.full.jsonl',
                     'passages.main.jsonl', 'dev.gold.jsonl', 'dev.questions.jsonl'):
            assert prior['file_sha256'][name] == manifest['file_sha256'][name], name
        expected_tests, new_audit, new_anchors = extend_questions(
            main, {row['doc_id']:row for row in full_docs}, by_id, splits['dev'], original
        )
        assert splits['test'] == expected_tests
        saved_audit = json.loads((FROZEN/'test200-validation.json').read_text())
        assert saved_audit['new_audit'] == new_audit and saved_audit['new_anchor_count'] == new_anchors
        extension_audit = {r['question_id']:r for r in new_audit}
        expected_counts['test'] = tuple(n + ADDITION[cat] for cat,n in zip(CLASSES, COUNTS['test']))
        expected_neg['test'] = tuple(n + NEG_ADDITION[cat] for cat,n in zip(CLASSES, NEG['test']))
    assert manifest['splits'] == {split:list(values) for split,values in expected_counts.items()}
    assert manifest['unanswerable'] == {split:list(values) for split,values in expected_neg.items()}
    body = {pid:identity(row['text']) for pid, row in by_id.items()}
    used, questions, audit = {}, set(), []
    for split, private in splits.items():
        assert [row['question_id'] for row in private] == [f'{split}-{i:03d}' for i in range(1,len(private)+1)]
        assert read_jsonl(FROZEN/f'{split}.questions.jsonl') == [
            {k:q[k] for k in ('question_id','question')} for q in private]
        for cat, total, negative in zip(CLASSES,expected_counts[split],expected_neg[split]):
            selected = [r for r in private if r['category']==cat]
            assert len(selected)==total and sum(not q['answerable'] for q in selected)==negative
        for row in private:
            signature = identity(row['question'])
            assert signature not in questions
            questions.add(signature)
            assert row['split'] == split and bool(row['evidence_groups']) == row['answerable']
            citations = [k for group in row['evidence_groups'] for k in group]
            targets = set(row['related_doc_ids']) | {by_id[k]['doc_id'] for k in citations}
            for doc in targets:
                assert used.setdefault(doc, split) == split and main[doc]['category'] == row['category']
            if row['answerable']:
                assert row['reference_answer']
                if all(by_id[k]['field']=='meta' for k in citations):
                    numbers = set(re.findall(r'\d+(?:\.\d+)?', row['reference_answer']))
                    evidence_numbers = set(re.findall(r'\d+(?:\.\d+)?', ' '.join(by_id[k]['text'] for k in citations)))
                    assert numbers <= evidence_numbers, row['question_id']
                continue
            assert row['reason']
            if row['question_id'] in extension_audit:
                audit.append(extension_audit[row['question_id']])
                continue
            assert len(targets) == 1
            doc_id = next(iter(targets))
            doc = main[doc_id]
            keys = [identity(doc['title']),identity(doc['artifact_id'])]
            near = {record['doc_id'] for pid, record in by_id.items() if any(k in body[pid] for k in keys)}
            matched = {term:[pid for pid, text in body.items()
                            if by_id[pid]['doc_id'] in near and identity(term) in text]
                       for term in MISSING_TERMS[doc_id]}
            audit.append({'question_id':row['question_id'], 'target':doc_id,
                          'scanned_passages':len(body), 'related_documents':sorted(near),
                          'attribute_hits':{k:v for k,v in matched.items() if v}, 'reason':row['reason']})
    assert len(questions) == sum(map(sum, expected_counts.values()))
    assert len(audit) == sum(map(sum, expected_neg.values()))
    dump_json(FROZEN/'validation.json', {'full_records':len(full_docs), 'main_records':len(main), 'shared_passages_checked':len(by_id),
                                        'questions':len(questions), 'unanswerable_audit':audit})
    for item in audit:
        if len(item.get('related_documents', [])) > 1 or item.get('attribute_hits') or item.get('term_hits'):
            print(json.dumps(item, ensure_ascii=False))
    print(f'Validated quota, split, provenance and fingerprints for {len(questions)} questions, including {len(audit)} unanswerable labels.')


if __name__=='__main__':
    validate()
