"""Build the printable report from the recorded test run."""
import json
import subprocess
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .common import FROZEN, ROOT, RUNS, read_jsonl, sha

NAMES = {'direct':'直接 LLM','bm25':'BM25-RAG','dense':'向量 RAG','hybrid':'混合 RAG'}
CLASSES = {'bronzes':'铜器','ceramics':'陶瓷器','jades':'玉器','enamel_wares':'珐琅器'}
FOREST = colors.HexColor('#1E483E')
INK = colors.HexColor('#263430')
MUTED = colors.HexColor('#536A60')
RULE = colors.HexColor('#CBD9D0')
PALE = colors.HexColor('#F0F5F0')


def pct(number):
    return '—' if number is None else f'{number:.1%}'


def seconds(milliseconds):
    return '—' if milliseconds is None else f'{milliseconds/1000:.2f}'


def report():
    results = RUNS / 'test'
    stats = json.loads((results/'summary.json').read_text())
    assert stats['scored']==800
    extended=json.loads((results/'test200-breakdown.json').read_text())['methods']
    corpus_manifest = json.loads((FROZEN/'manifest.json').read_text())
    config = json.loads((FROZEN/'experiment.json').read_text())
    tabs = stats['methods']
    raw = read_jsonl(results/'per_question.jsonl')
    audit = read_jsonl(results/'review_queue.jsonl')
    reviewed_flags = sum(row['reviewed'] for row in audit)
    passages = {r['passage_id']:r for r in read_jsonl(FROZEN/'passages.main.jsonl')}
    cases = read_jsonl(results/'cases.jsonl')
    dev_grid = json.loads((RUNS/'dev.k-grid.json').read_text())
    best = max(tabs, key=lambda k: tabs[k]['answer_accuracy'])
    top_recall = max(m['recall_at_k'] for m in tabs.values() if m['recall_at_k'] is not None)
    best_retrieval = '和'.join(NAMES[key] for key,m in tabs.items() if m['recall_at_k'] == top_recall)
    gold = {row['question_id']: row for row in read_jsonl(FROZEN/'test.gold.jsonl')}
    outs = {(key,row['question_id']):row for key in tabs for row in read_jsonl(results/f'{key}.jsonl')}
    seen_cases = {(row['method'],row['question_id']) for row in cases}
    for row in raw:
        key = row['method'], row['question_id']
        if key in seen_cases or row['method']=='direct':
            continue
        if row['answerable'] and row['status']=='refuse' or row['correct_refusal'] is True:
            q, pred = gold[key[1]], outs[key]
            cases.append({**row, 'question':q['question'], 'answer':pred['answer'],
                          'reference':q['reference_answer'], 'evidence_groups':q['evidence_groups']})
    font_name = 'WenQuanYi Zen Hei'
    family, font = subprocess.check_output(
        ['fc-match', '-f', '%{family}\n%{file}', font_name], text=True
    ).splitlines()
    if font_name not in family.split(','):
        raise RuntimeError('生成中文 PDF 需要字体 WenQuanYi Zen Hei（Debian/Ubuntu：fonts-wqy-zenhei）。')
    pdfmetrics.registerFont(TTFont('ZH',font,subfontIndex=0))
    styles = {
        'title': ParagraphStyle('title',fontName='ZH',fontSize=25,leading=33,textColor=FOREST,spaceAfter=9,wordWrap='CJK'),
        'sub': ParagraphStyle('sub',fontName='ZH',fontSize=10.5,leading=16,textColor=MUTED,spaceAfter=8,wordWrap='CJK'),
        'head': ParagraphStyle('head',fontName='ZH',fontSize=15,leading=20,textColor=FOREST,spaceBefore=15,spaceAfter=8, keepWithNext=True,wordWrap='CJK'),
        'body': ParagraphStyle('body',fontName='ZH',fontSize=10.6,leading=17,textColor=INK,spaceAfter=7,wordWrap='CJK',alignment=TA_LEFT),
        'small': ParagraphStyle('small',fontName='ZH',fontSize=9.1,leading=14.1,textColor=MUTED,spaceAfter=6,wordWrap='CJK'),
        'table': ParagraphStyle('table',fontName='ZH',fontSize=9.4,leading=13,wordWrap='CJK',textColor=INK),
        'th': ParagraphStyle('th',fontName='ZH',fontSize=9.4,leading=13,wordWrap='CJK',textColor=colors.white),
    }
    story=[]
    def p(text, kind='body'):
        story.append(Paragraph(escape(text),styles[kind]))
    def section(text):
        p(text,'head')
    def table(rows,widths):
        elements=[[Paragraph(escape(str(item)),styles['th' if i==0 else 'table'])
                   for item in row] for i,row in enumerate(rows)]
        tab=Table(elements,colWidths=widths,repeatRows=1,hAlign='LEFT')
        tab.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),FOREST),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),
            ('LINEBELOW',(0,0),(-1,0),0.5,FOREST),
            ('LINEBELOW',(0,-1),(-1,-1),0.5,RULE),
            ('VALIGN',(0,0),(-1,-1),'TOP'),
            ('TOPPADDING',(0,0),(-1,-1),6),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),
        ]))
        story.extend([tab,Spacer(1,7)])
    def linked(label,url):
        story.append(Paragraph(f"{escape(label)}　<link href='{escape(url)}' color='#1E483E'>{escape(url)}</link>",styles['small']))
    p('自然语言理解课程设计 · 任务 6','sub')
    p('基于检索增强生成的文物知识问答','title')
    p('台北故宫开放馆藏 · 多类别主库 · 200 题正式评测 · AutoDL RTX 4090 D','sub')
    section('摘要')
    p(f'本项目在同一生成模型上比较直接问答、BM25 检索增强、向量检索增强和混合检索增强。正式知识库含 1,000 条馆藏，开发集 30 题，测试集 200 题。共生成并评估 {stats["scored"]} 条测试回答。'
      f'{NAMES[best]}在有答案题上的正确率最高，为 {pct(tabs[best]["answer_accuracy"])}。'
      f'三种检索方法中，{best_retrieval}的 Recall@{stats["k"]} 达到 {pct(top_recall)}。系统同时支持 28,826 条全库的交互查询和引用追溯。')
    p('关键词　文物问答、RAG、BM25、向量检索、引用溯源','small')
    section('1　任务与相关工作')
    p('馆藏资料包含异体字、题款、长短不一的说明，以及名称相近但身份不同的器物。系统接收自然语言问题，并依据馆藏文字给出答案和出处。若固定知识库缺少所需材料，系统明确提示证据不足。'
      '本设计采用检索增强生成思路 [1]，比较 BM25 [2]、中文稠密嵌入 [3] 和倒数排名融合 RRF [4]，观察同一生成模型在不同证据输入下的表现。')
    section('2　数据、划分和预处理')
    table([['类别','正式库','开发题 / 无答案','测试题 / 无答案'],
           ['铜器','400','12 / 2','80 / 12'],['陶瓷器','250','8 / 1','50 / 8'],
           ['玉器','250','7 / 1','50 / 8'],['珐琅器','100','3 / 1','20 / 2'],
           ['合计','1,000','30 / 5','200 / 30']],[111,101,140,139])
    p(f'上游资料为台北故宫开放文字的整理版 v0.1.1 [5–6]。正式库按类别分层，固定种子 {corpus_manifest["seed"]}，优先选有来源链接且馆藏说明达到 35 字符的高质量条目。'
      f'基本资料自成一段，长说明按至多 {corpus_manifest["chunk"]["characters"]} 字符、{corpus_manifest["chunk"]["overlap"]} 字符重叠切分。主库 {len(passages):,} 段，原文保留繁体，检索时做繁简归一。'
      '开发与测试的证据对象互不重叠。含多条必需证据的题目单独设证据组。原测试 100 题的题面和标签保留，新增 100 题。其中 66 道由 Codex 逐题编写，34 道从结构化馆藏字段生成。新增的 15 道无答案题覆盖未收录、同名混淆、证据仅部分可答，各 5 道。')
    section('3　方法与实验设置')
    p(f'四种方法共用 Qwen3-8B（BF16），采用零样本推理，关闭思考与采样，并禁用模型默认解码参数覆盖，最大输出 {config["max_new_tokens"]} token。直接问答不读取馆藏资料。BM25 使用汉字单字与相邻双字，保留数字和拉丁词。向量检索使用 BGE-small-zh-v1.5 的归一化 512 维向量和余弦相似度。'
      f'混合检索各取两路前 {config["candidates"]}，以 RRF 常数 {config["rrf_constant"]} 融合。证据预算为 {config["evidence_token_budget"]} token。')
    grid=[['开发集 K','BM25 Recall','向量 Recall','混合 Recall','三路平均']]
    for k in sorted({r['k'] for r in dev_grid}):
        by={r['method']:r['recall'] for r in dev_grid if r['k']==k}
        grid.append([k,pct(by['bm25']),pct(by['dense']),pct(by['hybrid']),pct(sum(by.values())/len(by))])
    table(grid,[83,103,99,101,105])
    p(f'在 25 道有答案开发题上比较 K，按三种检索的平均 Recall、平均 MRR、较小 K 的顺序确定参数。最终统一 K={config["k"]}。正式实验环境为 AutoDL RTX 4090 D，Python 3.10、PyTorch 2.8 CUDA 12.6、Transformers 4.56.2。上一版生成器默认参数覆盖了采样配置，本版显式禁用覆盖，对 200 题全部重新生成和判分。')
    section('4　正式实验结果')
    data=[['方法','答对率','拒答率','Recall@K','MRR@K','引用准确','证据支持','中位秒']]
    for key,m in tabs.items():
        data.append([NAMES[key],pct(m['answer_accuracy']),pct(m['correct_refusal_rate']),
                     pct(m['recall_at_k']),'—' if m['mrr_at_k'] is None else f'{m["mrr_at_k"]:.3f}',
                     pct(m['citation_accuracy']),pct(m['evidence_support_rate']),seconds(m['median_latency_ms'])])
    table(data,[82,57,57,65,57,59,60,54])
    p('答对率以 170 道有答案题为分母，正确拒答率以 30 道无答案题为分母。Recall@K 为每题命中的必需证据组占比，再跨题平均。MRR@K 取首个相关段落排名的倒数。引用准确率按引用计数，证据支持率按 RAG 实质作答计数。耗时包括检索和生成，模型启动和建索引另计。正式生成的 PyTorch 峰值显存分配为 15.8 GiB。','small')
    breakdown=[['方法']+list(CLASSES.values())+['P95 耗时（秒）','格式 / 运行异常']]
    for key,m in tabs.items():
        breakdown.append([NAMES[key]]+[pct(m['by_category'][cat]['answer_accuracy']) for cat in CLASSES]
                         +[seconds(m['p95_latency_ms']),f'{m["format_errors"]} / {m["runtime_errors"]}'])
    table(breakdown,[85,60,60,60,60,85,81])
    p(f'直接问答在有答案题上答对 {sum(r["answer_correct"] is True for r in raw if r["method"]=="direct")} 道。'
      f'混合检索在有答案题上答对 {sum(r["answer_correct"] is True for r in raw if r["method"]=="hybrid")} 道，正确拒答 {sum(r["correct_refusal"] is True for r in raw if r["method"]=="hybrid")} 道。'
      '类别样本分母不同，尤其珐琅器有答案题为 18 道，类别百分比需与样本数一起解释。')
    section('5　拒答分型')
    groups=('缺项','文物未收录','同名文物混淆','证据仅部分可答')
    refusal_rows=[['方法','缺项','文物未收录','同名混淆','部分可答','有答案题误拒']]
    for method,m in extended.items():
        refusal_rows.append([NAMES[method],*[f'{m["by_negative"][kind]["correct"]}/{m["by_negative"][kind]["n"]}'
                              for kind in groups],f'{m["false_refusals"]}/{m["positive_n"]}'])
    table(refusal_rows,[82,57,85,79,78,110])
    partial = '，'.join(f'{NAMES[key]} {row["grounded_partial_answers"]} 条' for key,row in extended.items())
    p('缺项列是原有 15 题，后面三列是新增题。每种新增类型仅 5 题，单题就会改变 20 个百分点。部分可答题的完整作答缺少依据，统一协议要求明确输出拒答状态。'
      f'另外，逐条复核了部分可答题中的作答：只回答有证据的部分且明确指出缺项的记录为{partial}。这些记录的状态为作答，在拒答率分子中记 0。')
    section('6　典型案例与局限')
    selections=[
        ('有证据的正确回答', lambda x:x.get('answer_correct') and x.get('evidence_supported')),
        ('检索漏召回', lambda x:x['method']!='direct' and x['recall'] is not None and x['recall']<1),
        ('证据未覆盖回答', lambda x:x.get('evidence_supported') is False),
        ('可答一半的拒答', lambda x:x.get('correct_refusal') is True and gold[x['question_id']]['kind']=='证据仅部分可答'),
        ('新增无答案题的拒答协议失分', lambda x:x.get('correct_refusal') is False and int(x['question_id'][5:])>100),
        ('有答案题误拒答', lambda x:x['answerable'] and x['status']=='refuse'),
    ]
    used=set()
    for label,predicate in selections:
        ordered=sorted(cases,key=lambda row:(row['method']!='hybrid',int(row['question_id'][5:])<=100,len(row['answer']),row['question_id']))
        if label=='有答案题误拒答':
            ordered.sort(key=lambda row: row['question_id']!='test-059')
        example=next((x for x in ordered if x['question_id'] not in used and predicate(x)),None)
        if not example:
            continue
        used.add(example['question_id'])
        body=(f'{label}　{example["question_id"]} / {NAMES[example["method"]]}。所问内容为“{example["question"]}”'
              f'　模型回答“{example["answer"][:190]}”　判分依据为{example["reason"][:100]}')
        group = example.get('evidence_groups') or []
        if group and group[0]:
            reference = passages[group[0][0]]
            link_text = f"<link href='{escape(reference['source_url'])}' color='#1E483E'>馆藏证据 · {escape(reference['title'])}</link>"
            block = [Paragraph(escape(body),styles['body']),Paragraph(link_text,styles['small'])]
        else:
            block = [Paragraph(escape(body),styles['body'])]
        story.append(KeepTogether(block))
    p(f'语义评分以 Qwen2.5-7B-Instruct 盲评为主。无有效输出或有答案题明确拒答时使用规则判分。Codex 复核了队列中的 {reviewed_flags}/{stats["flags"]} 条标记记录以及全量无答案题的输出，共留下 {stats["codex_reviewed"]} 条带依据的记录。'
      'Codex 参与出题、核对文字证据、实现与复核；正式评分冻结时人工复核为 0。模型判分可能偏向与参考答案表述相近的回答，模型预训练中也可能包含公开的馆藏事实。部分结构化题沿用目录品名，可能更有利于词项匹配。'
      '拒答结果只代表固定知识库中的四类问题，尤其新增类别样本较少。直接问答使用保守提示，其答对率需要结合误拒答率解释。全库仅用于演示。')
    section('7　结论与复现')
    p(f'实例实现了四路中文文物问答、证据引用和知识不足提示。测试中 {NAMES[best]}取得最高答案正确率，{best_retrieval}取得最高检索召回。'
      '复现实验时依次准备数据、建索引、运行开发集参数选择、冻结测试配置、批量生成并判分。逐题输出、配置版本及来源随项目保留。')
    p('测试运行配置 SHA-256　'+sha(FROZEN/'experiment.json'),'small')
    p('项目仓库　https://github.com/SelwynNG668/cultural-relics-rag','small')
    section('参考文献和数据')
    linked('[1] Lewis 等，Retrieval-Augmented Generation，NeurIPS 2020。','https://arxiv.org/abs/2005.11401')
    linked('[2] Robertson 和 Zaragoza，The Probabilistic Relevance Framework，2009。','https://doi.org/10.1561/1500000019')
    linked('[3] Xiao 等，C-Pack，SIGIR 2024。','https://arxiv.org/abs/2309.07597')
    linked('[4] Cormack 等，Reciprocal Rank Fusion，SIGIR 2009。','https://doi.org/10.1145/1571941.1572114')
    linked('[5] 國立故宮博物院，臺北，馆藏开放文字，CC BY 4.0。','https://digitalarchive.npm.gov.tw/opendata/')
    linked('[6] He, Shunan，NPM-Artifact-Explanation-Benchmark，CC BY-NC 4.0。','https://doi.org/10.57967/hf/10612')
    destination=ROOT/'artifacts'/'task6-report.pdf'
    destination.parent.mkdir(parents=True, exist_ok=True)
    def page(canvas,doc):
        width,height=A4
        canvas.setStrokeColor(RULE)
        canvas.line(doc.leftMargin,42,width-doc.rightMargin,42)
        canvas.setFont('ZH',8.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(doc.leftMargin,29,'任务 6　基于 RAG 的文物知识问答')
        canvas.drawRightString(width-doc.rightMargin,29,str(doc.page))
    pdf=SimpleDocTemplate(str(destination),pagesize=A4,leftMargin=52,rightMargin=52,topMargin=52,bottomMargin=54,
                          title='基于检索增强生成的文物知识问答')
    pdf.build(story,onFirstPage=page,onLaterPages=page)
    print(destination)
