"""Shared corpus and deterministic lexical, vector and rank-fusion retrieval."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix

from .common import DATA, FROZEN, ROOT, dump_json, read_jsonl, sha, simplified

TERMS = re.compile(r'[\u3400-\u9fff]+|[a-z]+|[0-9]+(?:\.[0-9]+)?')
CANDIDATES = 50
RRF_CONSTANT = 60
EMBEDDING_QUERY_PREFIX = '为这个句子生成表示以用于检索相关文章：'


def tokens(text):
    result = []
    for token in TERMS.findall(simplified(text).lower()):
        if '\u3400' <= token[0] <= '\u9fff':
            result.extend(token)
            result.extend(a + b for a, b in zip(token, token[1:]))
        else:
            result.append(token)
    return result


class BM25:
    def __init__(self, rows):
        vectors, vocabulary, frequencies = [], {}, Counter()
        for row in rows:
            counts = Counter(vocabulary.setdefault(token, len(vocabulary)) for token in tokens(row['text']))
            vectors.append(counts)
            frequencies.update(counts.keys())
        lengths = np.asarray([sum(counts.values()) for counts in vectors], dtype=np.float32)
        average = max(1.0, float(lengths.mean()))
        idf = [np.log1p((len(vectors) - frequencies[idx] + 0.5)/(frequencies[idx] + 0.5))
               for idx in range(len(vocabulary))]
        values, indices, indptr = [], [], [0]
        for length, counts in zip(lengths, vectors):
            norm = 1.5 * (0.25 + 0.75 * length / average)
            for idx, freq in sorted(counts.items()):
                indices.append(idx)
                values.append(idf[idx] * 2.5 * freq / (freq + norm))
            indptr.append(len(values))
        self.weights = csr_matrix((np.asarray(values, dtype=np.float32), indices, indptr),
                                  shape=(len(rows), len(vocabulary)))
        self.vocabulary = vocabulary

    def scores(self, question):
        columns = sorted({self.vocabulary[token] for token in tokens(question) if token in self.vocabulary})
        if not columns:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, columns].sum(axis=1)).ravel()


class Embedder:
    def __init__(self, device='cpu'):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(min(12, torch.get_num_threads()))
        root = ROOT / 'models' / 'embedding'
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            root, local_files_only=True, torch_dtype=torch.float16 if device == 'cuda' else torch.float32
        ).to(device).eval()
        self.device = device

    def encode(self, texts, batch_size=96):
        batches = []
        for start in range(0, len(texts), batch_size):
            batch = [simplified(val) for val in texts[start:start + batch_size]]
            encoded = self.tokenizer(batch, return_tensors='pt', padding=True,
                                     truncation=True, max_length=512).to(self.device)
            with self.torch.inference_mode():
                vectors = self.model(**encoded).last_hidden_state[:, 0].float()
                vectors = self.torch.nn.functional.normalize(vectors, p=2, dim=1)
            batches.append(vectors.cpu().numpy())
        return np.concatenate(batches)


def corpus_path(scope):
    return FROZEN / f'passages.{scope}.jsonl'


def embedding_paths(scope):
    directory = DATA / 'index'
    return directory / f'{scope}.npy', directory / f'{scope}.manifest.json'


def build_index(scope, device='cuda', batch_size=96):
    source = corpus_path(scope)
    rows = read_jsonl(source)
    index, manifest_path = embedding_paths(scope)
    index.parent.mkdir(exist_ok=True, parents=True)
    embedder = Embedder(device)
    norms, count = [], len(rows)
    scratch = index.with_suffix('.tmp.npy')
    mmap = np.lib.format.open_memmap(scratch, mode='w+', dtype=np.float32, shape=(count, 512))
    for start in range(0, count, batch_size):
        subset = rows[start:start + batch_size]
        vectors = embedder.encode([row['text'] for row in subset], batch_size)
        mmap[start:start + len(subset)] = vectors
        norms.extend(np.linalg.norm(vectors, axis=1).tolist())
        if start // batch_size % 50 == 0 or start + len(subset) == count:
            print(f'{scope} {start + len(subset)}/{count}', flush=True)
    mmap.flush()
    del mmap
    assert min(norms) > 0.99 and max(norms) < 1.01
    os.replace(scratch, index)
    dump_json(manifest_path, {'rows': count, 'dimensions': 512, 'passage_sha256': sha(source),
                              'embedding': 'BAAI/bge-small-zh-v1.5', 'device': device})
    print(f'{scope} embedding index ready {index.name}', flush=True)


class Corpus:
    def __init__(self, scope, embedder=None):
        self.scope = scope
        self.rows = read_jsonl(corpus_path(scope))
        self.by_id = {row['passage_id']: row for row in self.rows}
        self.lexical = BM25(self.rows)
        self.embedder = embedder
        self.index = None

    def _vectors(self):
        if self.index is None:
            index, manifest = embedding_paths(self.scope)
            info = json.loads(manifest.read_text())
            if info['passage_sha256'] != sha(corpus_path(self.scope)):
                raise ValueError(f'{self.scope} passage/index fingerprint mismatch')
            self.index = np.load(index, mmap_mode='r')
            assert self.index.shape == (len(self.rows), 512)
        return self.index

    def retrieve(self, question, method, k, precomputed=None):
        if method == 'direct':
            return []
        lexical_rank = []
        dense_rank = []
        if method in ('bm25', 'hybrid'):
            scores = self.lexical.scores(question)
            ranking = np.argsort(-scores, kind='stable')[:CANDIDATES]
            lexical_rank = [int(idx) for idx in ranking if scores[idx] > 0]
        if method in ('dense', 'hybrid'):
            if precomputed is None:
                if self.embedder is None:
                    self.embedder = Embedder()
                precomputed = self.embedder.encode([EMBEDDING_QUERY_PREFIX + question])[0]
            scores = self._vectors() @ precomputed
            dense_rank = np.argsort(-scores, kind='stable')[:CANDIDATES].tolist()
        if method == 'hybrid':
            ranks = defaultdict(float)
            for ordering in (lexical_rank, dense_rank):
                for rank, idx in enumerate(ordering, 1):
                    ranks[idx] += 1 / (RRF_CONSTANT + rank)
            ordered = sorted(ranks, key=lambda idx: (-ranks[idx], idx))
        else:
            ordered = lexical_rank if method == 'bm25' else dense_rank
        return [self.rows[idx] for idx in ordered[:k]]


def retrieval_scores(gold, ranked):
    groups = [set(group) for group in gold['evidence_groups']]
    if not groups:
        return None
    seen = set(ranked)
    recall = sum(bool(group & seen) for group in groups) / len(groups)
    valid = set.union(*groups)
    mrr = next((1 / rank for rank, passage_id in enumerate(ranked, 1) if passage_id in valid), 0.0)
    return recall, mrr


def tune():
    annotated = read_jsonl(FROZEN / 'dev.gold.jsonl')
    corpus = Corpus('main')
    embedder = Embedder()
    questions = [row for row in annotated if row['answerable']]
    vectors = embedder.encode([EMBEDDING_QUERY_PREFIX + row['question'] for row in questions])
    rows = []
    for k in (3, 5, 8):
        for method in ('bm25', 'dense', 'hybrid'):
            scores = [retrieval_scores(q, [r['passage_id'] for r in
                      corpus.retrieve(q['question'], method, k, vector)])
                      for q, vector in zip(questions, vectors)]
            rows.append({'k': k, 'method': method, 'n': len(scores),
                         'recall': float(np.mean([s[0] for s in scores])),
                         'mrr': float(np.mean([s[1] for s in scores]))})
    def order(k):
        return (np.mean([r['recall'] for r in rows if r['k'] == k]),
                np.mean([r['mrr'] for r in rows if r['k'] == k]), -k)
    chosen = max((3, 5, 8), key=order)
    config = {'k': chosen, 'evidence_token_budget': 2048, 'max_input_tokens': 3840,
              'max_new_tokens': 256, 'rrf_constant': RRF_CONSTANT, 'candidates': CANDIDATES,
              'scope': 'main', 'decode': 'greedy', 'think': False,
              'generator': 'Qwen/Qwen3-8B', 'revision': 'b968826d9c46dd6066d109eabc6255188de91218',
              'frozen_data_manifest': sha(FROZEN / 'manifest.json')}
    dump_json(FROZEN / 'experiment.json', config)
    dump_json(ROOT / 'runs' / 'dev.k-grid.json', rows)
    print('frozen:', json.dumps(config, ensure_ascii=False))
