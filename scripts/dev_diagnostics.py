"""Post-hoc dev diagnostics. No parameter changes to the evaluated system."""
import json, statistics, sys
from pathlib import Path
import relic_rag.retrieval as r
from relic_rag.common import read_jsonl, FROZEN, RUNS, dump_json
from relic_rag import inference as gen

def ablation():
    q=[x for x in read_jsonl(FROZEN/'dev.gold.jsonl') if x['answerable']]
    base=r.tokens
    def variant(n):
        def encode(text):
            return [t for t in base(text) if not ('\u3400'<=t[0]<='\u9fff') or len(t)==n]
        return encode
    c=r.Corpus('main')
    v=r.Embedder().encode([r.EMBEDDING_QUERY_PREFIX+x['question'] for x in q])
    records=[]
    def measure(tag,method):
        ordered=[[h['passage_id'] for h in c.retrieve(x['question'],method,8,e)] for x,e in zip(q,v)]
        for k in (1,3,5,8):
            scores=[r.retrieval_scores(x,h[:k]) for x,h in zip(q,ordered)]
            records.append(dict(variant=tag,k=k,n=len(scores),recall=statistics.mean(t[0] for t in scores),mrr=statistics.mean(t[1] for t in scores)))
    try:
        for mode,n in [('uni',1),('bi',2),('both',0)]:
            r.tokens=variant(n) if n else base
            c.lexical=r.BM25(c.rows)
            measure(mode,'bm25')
        for depth in (10,25,50):
            for weight in (10,60,100):
                r.CANDIDATES=depth
                r.RRF_CONSTANT=weight
                measure(f'rrf-{depth}-{weight}','hybrid')
    finally:
        r.tokens=base
        r.CANDIDATES,r.RRF_CONSTANT=50,60
    dump_json(RUNS/'supplement-dev.json',records)
    print([x for x in records if x['k']==8])
def prompts():
    rows=read_jsonl(FROZEN/'dev.questions.jsonl')
    model=gen.LocalModel('generator')
    c=r.Corpus('main')
    base=gen.DIRECT
    out=[]
    for label,txt in [('original',base),('neutral','独立回答，不使用检索资料，citations 始终为空。'),('try','独立回答，不使用检索资料，citations 始终为空。请尽量依据已有知识回答，无法确认时说明缺失信息。')]:
        gen.DIRECT=txt
        for row in rows:
            a=gen.answer(model,c,row['question'],'direct',gen.config_for_run())
            out.append({**row,'setting':label,'instruction':txt,**a})
        dump_json(RUNS/'supplement-prompts.json',out)
        print(label,len(out),flush=True)
if __name__=='__main__':
    (prompts if '--prompts' in sys.argv else ablation)()

