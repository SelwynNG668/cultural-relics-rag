"""Single-process local web demo using the batch inference pipeline."""
import logging
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal

from .common import ROOT
from .inference import LocalModel, answer, config_for_run
from .retrieval import Corpus, Embedder

app = FastAPI(title='故宫文物问答')
resources = {}
gpu_lock = Lock()
logger = logging.getLogger(__name__)


class Request(BaseModel):
    question: str = Field(min_length=1, max_length=240)
    scope: Literal['main', 'full'] = 'main'
    method: Literal['direct', 'bm25', 'dense', 'hybrid'] = 'hybrid'


@app.get('/')
def home():
    return FileResponse(ROOT / 'relic_rag' / 'static' / 'index.html')


@app.get('/health')
def health():
    return {'status': 'available', 'loaded': 'generator' in resources}


@app.post('/api/ask')
def ask(request: Request):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail='请输入问题。')
    with gpu_lock:
        try:
            if 'generator' not in resources:
                model, embedding = LocalModel('generator'), Embedder()
                resources.update(generator=model, embedding=embedding)
            if request.scope not in resources:
                resources[request.scope] = Corpus(request.scope, resources['embedding'])
            corpus = resources[request.scope]
            result = answer(resources['generator'], corpus, question, request.method, config_for_run())
        except Exception as exc:
            logger.exception("Local inference request failed")
            raise HTTPException(status_code=503, detail='问答服务暂时无法完成本次请求。请查看服务器日志。') from exc
    result['evidence'] = [corpus.by_id[pid] for pid in result['citations']]
    result['retrieved_passages'] = [corpus.by_id[pid] for pid in result['context_ids']]
    result['scope'] = request.scope
    result['method'] = request.method
    result.pop('raw', None)
    return result
