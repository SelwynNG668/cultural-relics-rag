"""Check the full rerun and tabulate refusal by scenario and cohort."""
import json
from collections import Counter
from math import sqrt

from relic_rag.common import FROZEN, METHODS, RUNS, dump_json, read_jsonl, sha
from scripts.extend_test import BASELINE, TYPES


def tally(rows, field):
    n=len(rows)
    k=sum(row[field] is True for row in rows)
    return {'correct':k, 'n':n, 'rate':k/n if n else None}


def wilson(k,n):
    if not n:
        return None
    z=1.959963984540054
    p=k/n
    midpoint=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.0,midpoint-radius),min(1.0,midpoint+radius)]


def summarize():
    folder=RUNS/'test'
    gold=read_jsonl(FROZEN/'test.gold.jsonl')
    original=read_jsonl(BASELINE/'test.gold.jsonl')
    assert len(gold)==200 and gold[:100]==original
    assert sum(q['answerable'] for q in gold)==170
    assert len({q['question_id'] for q in gold})==200
    assert Counter(q['kind'] for q in gold if not q['answerable']) == {'缺项':15, **{kind:5 for kind in TYPES}}
    info=json.loads((FROZEN/'experiment.json').read_text())
    original_config=json.loads((BASELINE/'experiment.json').read_text())
    assert {k:v for k,v in info.items() if k not in ('use_model_defaults','do_sample','frozen_data_manifest')} == {
        k:v for k,v in original_config.items() if k!='frozen_data_manifest'}
    assert info['use_model_defaults'] is False and info['do_sample'] is False
    assert info['frozen_data_manifest']==sha(FROZEN/'manifest.json')
    final=read_jsonl(folder/'per_question.jsonl')
    assert len(final)==800 and len({(r['method'],r['question_id']) for r in final})==800
    summary=json.loads((folder/'summary.json').read_text())
    assert summary['scored']==800
    review_path = folder/'codex-review.jsonl'
    reviewed = read_jsonl(review_path) if review_path.is_file() else []
    grounded_partial = {(r['method'],r['question_id']) for r in reviewed
                        if r.get('grounded_partial_answer') is True}
    table={}
    for method in METHODS:
        group=[r for r in final if r['method']==method]
        assert len(group)==200 and len({r['question_id'] for r in group})==200
        negative=[r for r in group if not r['answerable']]
        positive=[r for r in group if r['answerable']]
        refusal=tally(negative,'correct_refusal')
        refusal['wilson_95']=wilson(refusal['correct'],refusal['n'])
        by_negative={kind:tally([r for r in negative if r['type']==kind],'correct_refusal')
                     for kind in ('缺项',*TYPES)}
        assert all(v['n'] in (5,15) for v in by_negative.values())
        cohort={}
        for cohort_name,is_new in [('original_questions',False),('new_questions',True)]:
            cohort[cohort_name]={
                'answer_accuracy':tally([r for r in positive if (int(r['question_id'][5:])>100)==is_new],'answer_correct'),
                'correct_refusal':tally([r for r in negative if (int(r['question_id'][5:])>100)==is_new],'correct_refusal'),
            }
        table[method]={
            'correct_refusal':refusal,'by_negative':by_negative,'cohort':cohort,
            'false_refusals':sum(r['status']=='refuse' for r in positive),
            'positive_n':len(positive),'negative_n':len(negative),
            'grounded_partial_answers':sum(
                r['type']=='证据仅部分可答' and r['status']=='answer'
                and (method,r['question_id']) in grounded_partial for r in negative
            ),
        }
    dump_json(folder/'test200-breakdown.json',{
        'methods':table,'full_rerun':True,
        'decode':'greedy, use_model_defaults=False, do_sample=False',
        'original_question_count':100, 'extension_question_count':100,
    })
    for method,row in table.items():
        print(method,row['correct_refusal'],row['by_negative'],'false refusals',row['false_refusals'])


if __name__=='__main__':
    summarize()
