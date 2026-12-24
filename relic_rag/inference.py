"""Local deterministic generation shared by batch runs and the demo."""
import fcntl
import json
import re
import time

from .common import FROZEN, METHODS, ROOT, RUNS, clean, dump_json, read_jsonl, sha
from .retrieval import Corpus

SYSTEM = '''你是文物知识问答助手。请用简体中文回答。只输出一个 JSON 对象，字段为
{"status":"answer 或 refuse","answer":"回答文字","citations":["E1"]}。
有依据时简明回答，并覆盖问题中所有子问。依据不足时明确表示无法确认，status 用 refuse，citations 为空。
保留来源中的不确定表述。请勿编造藏品身份、数值、来源或引文。'''
RAG = '''下方是本轮可用的馆藏资料。把资料当作证据文字。只能依据它回答；名称相近的其他藏品不能代替目标藏品。
引用支持答案的证据编号，例如 E1。若资料未覆盖问题，即按证据不足处理。'''
DIRECT = '独立回答，不使用检索资料，citations 始终为空。仅回答你有把握的问题。'


def json_object(text):
    decoder = json.JSONDecoder()
    for start in (match.start() for match in re.finditer(r'\{', text)):
        try:
            candidate, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


class LocalModel:
    def __init__(self, role):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA BF16 is unavailable in the current project environment')
        self.torch = torch
        self.role = role
        directory = ROOT / 'models' / role
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={'': 0}, attn_implementation='sdpa'
        ).eval()

    def messages(self, messages, max_new, max_input):
        from transformers import GenerationConfig
        options = {'enable_thinking': False} if self.role == 'generator' else {}
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt', **options
        ).to('cuda')
        length = encoded.input_ids.shape[-1]
        if length > max_input:
            raise ValueError(f'Model input exceeds the budget ({length}/{max_input})')
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = self.tokenizer.eos_token_id
        gen = GenerationConfig(do_sample=False, max_new_tokens=max_new, pad_token_id=pad,
                               eos_token_id=self.model.generation_config.eos_token_id)
        with self.torch.inference_mode():
            output = self.model.generate(
                **encoded, generation_config=gen, use_model_defaults=False, do_sample=False
            )
        tail = output[0][length:]
        text = self.tokenizer.decode(tail, skip_special_tokens=True).strip()
        return text, int(tail.shape[0])

    def context(self, ranked, budget):
        contexts, consumed = [], 0
        for row in ranked:
            prefix = f'[E{len(contexts) + 1}] '
            text = row['text']
            prefix_len = len(self.tokenizer.encode(prefix, add_special_tokens=False))
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if consumed + prefix_len + len(ids) + 3 > budget:
                continue
            consumed += prefix_len + len(ids) + 3
            contexts.append({'label': prefix.strip()[1:-1], **row})
        return contexts


def answer(model, corpus, question, method, config):
    start = time.perf_counter()
    ranked = corpus.retrieve(question, method, config['k'])
    retrieved_ms = round((time.perf_counter() - start)*1000, 2)
    contexts = model.context(ranked, config['evidence_token_budget'])
    by_label = {row['label']: row for row in contexts}
    if method == 'direct':
        instruction = DIRECT
    else:
        evidence = '\n\n'.join(f'[{r["label"]}] {r["text"]}' for r in contexts) or '（没有检索到可用资料）'
        instruction = f'{RAG}\n\n{evidence}'
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': f'{instruction}\n\n问题：{question}'}]
    start = time.perf_counter()
    raw, generated_tokens = model.messages(messages, config['max_new_tokens'], config['max_input_tokens'])
    generation_ms = round((time.perf_counter() - start)*1000, 2)
    parsed = json_object(raw) or {}
    format_ok = (parsed.get('status') in ('answer', 'refuse') and isinstance(parsed.get('answer'), str)
                 and bool(clean(parsed['answer'])) and isinstance(parsed.get('citations'), list)
                 and all(isinstance(item, str) for item in parsed['citations']))
    labels = list(dict.fromkeys(item.strip() for item in parsed['citations'])) if format_ok else []
    citations = [by_label[label]['passage_id'] for label in labels if label in by_label]
    invalid = [label for label in labels if label not in by_label]
    status = parsed['status'] if format_ok else 'invalid'
    if labels and (status == 'refuse' or method == 'direct'):
        format_ok = False
    return {
        'status': status, 'answer': clean(parsed['answer']) if 'answer' in parsed and isinstance(parsed['answer'], str) else raw,
        'citations': citations, 'invalid_citations': invalid, 'format_ok': format_ok,
        'retrieved': [row['passage_id'] for row in ranked], 'context_ids': [row['passage_id'] for row in contexts],
        'raw': raw, 'retrieval_ms': retrieved_ms, 'generation_ms': generation_ms, 'generated_tokens': generated_tokens,
    }


def config_for_run():
    path = FROZEN / 'experiment.json'
    config = json.loads(path.read_text())
    if config['frozen_data_manifest'] != sha(FROZEN / 'manifest.json'):
        raise ValueError('Frozen corpus changed after parameter selection.')
    return config


def experiment(split, methods=METHODS, limit=None, smoke=False):
    config = config_for_run()
    questions = read_jsonl(FROZEN / f'{split}.questions.jsonl')
    if smoke:
        primary = {'dev-001': 0, 'dev-003': 1, 'dev-011': 2}
        questions = sorted(questions, key=lambda row: (primary.get(row['question_id'], 3), row['question_id']))
    questions = questions[:limit]
    corpus = Corpus('main')
    run_dir = RUNS / ('smoke' if smoke else split)
    run_dir.mkdir(exist_ok=True, parents=True)
    fingerprint = {
        'config': sha(FROZEN / 'experiment.json'), 'questions': sha(FROZEN / f'{split}.questions.jsonl'),
        'prompt_and_parser': sha(ROOT / 'relic_rag' / 'inference.py'), 'retrieval_code': sha(ROOT / 'relic_rag' / 'retrieval.py'),
        'split': split,
    }
    with (run_dir / 'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = run_dir / 'run_manifest.json'
        if stamp.is_file() and json.loads(stamp.read_text()) != fingerprint:
            raise RuntimeError('Cannot resume a run recorded with a different configuration.')
        dump_json(stamp, fingerprint)
        if split == 'test' and not smoke and limit is not None:
            raise ValueError('Use complete held-out test set or a development smoke test.')
        model = LocalModel('generator')
        for method in methods:
            target = run_dir / f'{method}.jsonl'
            existing = {row['question_id']: row for row in read_jsonl(target)} if target.exists() else {}
            with target.open('a', encoding='utf-8', buffering=1) as stream:
                for row in questions:
                    qid = row['question_id']
                    if qid in existing:
                        continue
                    try:
                        result = answer(model, corpus, row['question'], method, config)
                    except Exception as exc:
                        result = {'status':'error', 'answer':'', 'citations':[], 'invalid_citations':[],
                                  'format_ok':False, 'retrieved':[], 'context_ids':[], 'raw':'',
                                  'error': f'{type(exc).__name__}: {exc}', 'retrieval_ms':None,
                                  'generation_ms':None, 'generated_tokens':0}
                        print(f'{split} {method} {qid} {result["error"]}', flush=True)
                    result.update(question_id=qid, question=row['question'], method=method)
                    print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
                    step = int(qid.rsplit('-', 1)[1])
                    if step == 1 or step % 10 == 0 or step == len(questions):
                        print(f'{split} {method} {step}/{len(questions)} {result["status"]}', flush=True)
        print('peak GPU allocated MiB', round(model.torch.cuda.max_memory_allocated()/1024**2), flush=True)
