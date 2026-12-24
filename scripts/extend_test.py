"""Freeze the independent 100-item extension without changing the original experiment."""
import json
import random
import re
from collections import Counter
from decimal import Decimal

from relic_rag.common import DATA, FROZEN, ROOT, SEED, dump_json, identity, read_jsonl, sha, simplified, write_jsonl
from relic_rag.data import CLASSES, REFUSAL, make_qa

BASELINE = DATA / 'baseline'
ADDITION = dict(zip(CLASSES, (40, 25, 25, 10)))
NEG_ADDITION = dict(zip(CLASSES, (6, 4, 4, 1)))
TYPES = ('文物未收录', '同名文物混淆', '证据仅部分可答')
HEIGHT = re.compile(r'(?:^|\s)高\s*(\d+(?:\.\d+)?)\s*公分(?:\s|$)')


def annotations(passages, main, full):
    output, audit = [], []
    main_rows = {pid: (item['doc_id'], identity(item['text'])) for pid,item in passages.items()}
    for line in (ROOT/'annotations/test200-positives.tsv').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        cat, kind, positions, question, answer = line.split('|')
        ids = positions.split(',')
        assert all(pid in passages and passages[pid]['category']==cat for pid in ids), (question,ids)
        output.append(make_qa('test',cat,question,answer,kind,ids))
    for line in (ROOT/'annotations/test200-negatives.tsv').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        cat, kind, positions, question, reason, attrs = line.split('|')
        target_id, *decoys = positions.split(',')
        target = full[target_id]
        assert target['category']==cat and kind in TYPES
        assert all(main[d]['category']==cat for d in decoys)
        if kind=='文物未收录':
            assert target_id not in main and not decoys
            assert all(identity(target['title']) != identity(doc['title']) for doc in main.values())
            related = []
        elif kind=='同名文物混淆':
            assert target_id not in main and decoys
            assert all(identity(target['title']) == identity(main[d]['title']) for d in decoys)
            related = []  # distractors remain separate from positive/reference evidence
        else:
            assert target_id in main and not decoys
            related = [target_id]
        identity_keys = {identity(target['artifact_id'])}
        if kind != '同名文物混淆':
            identity_keys.add(identity(target['title']))
        matching = sorted(pid for pid,(doc_id,text) in main_rows.items()
                          if any(key and key in text for key in identity_keys) or doc_id in related)
        if kind!='证据仅部分可答':
            assert not matching, (target_id,matching)
        terms = [t for t in attrs.split(',') if identity(t)]
        ticks = {term:[pid for pid,(_,text) in main_rows.items() if pid in matching and identity(term) in text]
                 for term in terms}
        result=make_qa('test',cat,question,REFUSAL,kind,related=related,reason=reason)
        result['missing_target']={'doc_id':target_id,'catalog_id':target['artifact_id'],
                                  'source_url':target['source_url'],'in_main':target_id in main,
                                  'confusable_main_documents':decoys}
        audit.append({'question':question,'kind':kind,'target':result['missing_target'],
                      'searched_main_passages':len(main_rows),'identity_matches':matching,
                      'term_hits':{key:v for key,v in ticks.items() if v},'reason':reason})
        output.append(result)
    assert Counter(r['kind'] for r in output if not r['answerable']) == {kind:5 for kind in TYPES}
    return output, audit


def structured(records, used, main):
    rng=random.Random(f'{SEED}-test200-metadata')
    names=Counter(identity(item['title']) for item in main.values())
    pool=list(sorted(main.values(),key=lambda item:item['doc_id']))
    rng.shuffle(pool)
    for cat,count in ADDITION.items():
        missing=count-sum(row['category']==cat for row in records)
        assert missing>=0
        candidates=[r for r in pool if r['category']==cat and r['doc_id'] not in used
                    and names[identity(r['title'])]==1 and r['period'] and r['dimensions']
                    and not re.search(r'待訂|待定|不詳|[□\[\]?]', r['period']+r['title'])
                    and re.search(r'\d', r['dimensions'])]
        measured=[(d,HEIGHT.search(d['dimensions']).group(1)) for d in candidates if HEIGHT.search(d['dimensions'])]
        for _ in range(min(5, missing//2)):
            a, ah=next((d,h) for d,h in measured if d['doc_id'] not in used)
            b, bh=next((d,h) for d,h in measured if d['doc_id'] not in used and d != a and Decimal(ah)!=Decimal(h))
            an,bn=simplified(a['title']),simplified(b['title'])
            tall=an if Decimal(ah)>Decimal(bh) else bn
            q=f'只看馆藏登记的器高，比较「{an}」和「{bn}」，哪件更高？两件分别多高？'
            answer=f'「{an}」高 {ah} 公分，「{bn}」高 {bh} 公分。「{tall}」更高。'
            records.append(make_qa('test',cat,q,answer,'两件文物尺寸比较',[a['doc_id']+':meta', b['doc_id']+':meta']))
            used.update((a['doc_id'],b['doc_id']))
            missing-=1
        remaining=[r for r in candidates if r['doc_id'] not in used]
        assert len(remaining)>=missing
        for i, doc in enumerate(remaining[:missing]):
            title, era, dims=(simplified(doc[field]) for field in ('title','period','dimensions'))
            if i%3==0:
                q,answer,kind=f'「{title}」在馆藏目录中的尺寸是怎样登记的？',dims,'尺寸'
            elif i%3==1:
                q,answer,kind=f'馆藏目录把「{title}」定在哪个时期？',era,'年代'
            else:
                q,answer,kind=f'「{title}」的年代和尺寸分别如何登记？',f'{era}。{dims}','年代与尺寸'
            records.append(make_qa('test',cat,q,answer,kind,[doc['doc_id']+':meta']))
            used.add(doc['doc_id'])


def extend_questions(main, full, passages, dev, original):
    assert len(dev)==30 and len(original)==100
    before=dev+original
    def anchors(q):
        return {passages[pid]['doc_id'] for group in q['evidence_groups'] for pid in group} | set(q['related_doc_ids'])
    old_used={doc_id for q in before for doc_id in anchors(q)}
    extra,audit=annotations(passages,main,full)
    assert all(not (anchors(q)&old_used) for q in extra)
    used=old_used|{doc_id for q in extra for doc_id in anchors(q)}
    structured(extra,used,main)
    assert len(extra)==100
    questions={identity(row['question']) for row in before}
    counts=Counter((r['category'],r['answerable']) for r in extra)
    assert counts == {(cat,flag):(total-NEG_ADDITION[cat] if flag else NEG_ADDITION[cat])
                      for cat,total in ADDITION.items() for flag in (True,False)},counts
    rng=random.Random(f'{SEED}/test200-order')
    rng.shuffle(extra)
    for i,q in enumerate(extra,101):
        signal=identity(q['question'])
        assert signal not in questions
        questions.add(signal)
        q['question_id']=f'test-{i:03d}'
        q['cohort']='extension'
        assert not (anchors(q)&old_used)
    audit_by_q={r['question']:r for r in audit}
    for q in extra:
        if q['question'] in audit_by_q:
            audit_by_q[q['question']]['question_id']=q['question_id']
    return original+extra, audit, len(used-old_used)


def build():
    base=json.loads((BASELINE/'manifest.json').read_text())
    assert base['source_sha256']==sha(DATA/'source/npm.parquet')
    for name in ('dev.gold.jsonl','dev.questions.jsonl','passages.main.jsonl','documents.main.jsonl',
                 'passages.full.jsonl','documents.full.jsonl'):
        assert sha(FROZEN/name)==base['file_sha256'][name],name
    original=read_jsonl(BASELINE/'test.gold.jsonl')
    assert read_jsonl(FROZEN/'test.gold.jsonl')[:100]==original
    config_path=FROZEN/'experiment.json'
    settings=json.loads((BASELINE/'experiment.json').read_text())
    if config_path.is_file():
        current=json.loads(config_path.read_text())
        ignored={'frozen_data_manifest','use_model_defaults','do_sample'}
        if {k:v for k,v in current.items() if k not in ignored} != {
            k:v for k,v in settings.items() if k not in ignored
        }:
            raise ValueError('开发集选出的配置与 200 题版冻结配置不一致，请核查开发集和索引版本。')
    main={r['doc_id']:r for r in read_jsonl(FROZEN/'documents.main.jsonl')}
    full={r['doc_id']:r for r in read_jsonl(FROZEN/'documents.full.jsonl')}
    passages={r['passage_id']:r for r in read_jsonl(FROZEN/'passages.main.jsonl')}
    dev=read_jsonl(FROZEN/'dev.gold.jsonl')
    tests,audit,new_anchor_count=extend_questions(main,full,passages,dev,original)
    extra=tests[100:]
    write_jsonl(FROZEN/'test.gold.jsonl',tests)
    write_jsonl(FROZEN/'test.questions.jsonl',({f:q[f] for f in ('question_id','question')} for q in tests))
    base.update({'evaluation_edition':'test200','splits':{'dev':(12,8,7,3),'test':(80,50,50,20)},
                 'unanswerable':{'dev':(2,1,1,1),'test':(12,8,8,2)},
                 'file_sha256':{path.name:sha(path) for path in sorted(FROZEN.glob('*.jsonl'))},
                 'previous_test_manifest_sha256':sha(BASELINE/'manifest.json'),
                 'preserved_original_test_sha256':sha(BASELINE/'test.gold.jsonl')})
    base['annotations']='Codex 编写或由结构化元数据生成；原 100 题的题面和标签保持不变；无人工核验。'
    dump_json(FROZEN/'manifest.json',base)
    settings['frozen_data_manifest']=sha(FROZEN/'manifest.json')
    settings['use_model_defaults']=False
    settings['do_sample']=False
    dump_json(config_path,settings)
    dump_json(FROZEN/'test200-validation.json',{'total':200,'answerable':170,'unanswerable':30,
              'old_test_count':len(original),'original_unchanged':tests[:100]==original,
              'new_audit':audit,'new_types':dict(Counter(q['kind'] for q in extra)), 'new_anchor_count':new_anchor_count})
    print('Frozen 200 questions:',Counter((r['category'],r['answerable']) for r in tests))
    for row in audit:
        print(row['question_id'],row['kind'],row['target']['doc_id'],row['term_hits'])


if __name__=='__main__':
    build()
