"""Record the local prototype, with captions and a real-results closing card."""
import json
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
URL = 'http://127.0.0.1:7860'
METHODS = {
    'direct':'直接 LLM', 'bm25':'BM25-RAG', 'dense':'向量 RAG', 'hybrid':'混合 RAG'
}
FRAMES = ART / 'demo-capture'
CAPTION = """text=>{
 let node=document.querySelector('#demo-caption')
 if(!node){
   node=document.createElement('aside');node.id='demo-caption'
   node.style.cssText='position:fixed;z-index:50;bottom:20px;left:30px;right:30px;background:#173b33;color:white;padding:12px 18px;border-radius:10px;font-size:19px;text-align:center;min-height:52px'
   document.body.append(node)
 } node.textContent=text
}"""


def require_reachable():
    with urlopen(URL+'/health',timeout=8) as r:
        assert json.load(r)['status']=='available'


def ask(page, question, method, scope, caption, hold):
    page.evaluate(CAPTION, caption)
    page.locator('#scope').select_option(scope)
    page.locator('#method').select_option(method)
    page.locator('#question').fill(question)
    with page.expect_response(lambda r:r.url.endswith('/api/ask') and r.request.method=='POST',timeout=180_000) as response:
        page.get_by_role('button',name='开始问答').click()
    api=response.value
    assert api.ok, (question,api.status,api.text())
    result=api.json()
    save=FRAMES/f'{scope}-{method}-{len(list(FRAMES.glob("*.json")))}.json'
    save.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    assert result['answer'], save
    page.wait_for_function("document.querySelector('#state').textContent.trim().length > 0")
    page.wait_for_timeout(hold*1000)
    return result


def closing_card(page, stats):
    heading='正式评测 · 1,000 条文物与 200 道测试题'
    rows=[]
    for method,m in stats['methods'].items():
        rows.append([METHODS[method],f'{m["answer_accuracy"]:.1%}',f'{m["correct_refusal_rate"]:.1%}',
                     '—' if m['recall_at_k'] is None else f'{m["recall_at_k"]:.1%}'])
    page.evaluate("""([heading,rows,k])=>{
      const app=document.querySelector('main');
      const style=document.createElement('style');
      style.textContent='table{width:100%;border-collapse:collapse;font-size:21px;margin-top:22px}th,td{padding:13px 14px;text-align:left;border-bottom:1px solid #d8ddd1}th{background:#214a3f;color:white}.foot{margin-top:25px;color:#52645b}';
      document.head.append(style);
      const title=document.createElement('h1');title.textContent=heading;title.style.marginTop='56px';
      const table=document.createElement('table');
      [['问答方法','答案正确率','正确拒答率','Recall@'+k],...rows].forEach((r,i)=>{
       const tr=document.createElement('tr');r.forEach(v=>{const td=document.createElement(i?'td':'th');td.textContent=v;tr.append(td)});table.append(tr)
      });
      const label=document.createElement('p');label.className='foot';label.textContent='答案和拒答分母分别为 170 题与 30 题。语义结果来自自动评估。';
      app.replaceChildren(title,table,label);window.scrollTo(0,0);
    }""",[heading,rows,stats['k']])
    page.evaluate(CAPTION,'四路共 800 条测试回答。表中数值取自实际运行结果。')


def main():
    require_reachable()
    stats=json.loads((ROOT/'runs/test/summary.json').read_text())
    FRAMES.mkdir(exist_ok=True)
    begin=time.monotonic()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
        context=browser.new_context(viewport={'width':1440,'height':850},record_video_dir=FRAMES,
                                    record_video_size={'width':1440,'height':850})
        page=context.new_page()
        page.goto(URL,wait_until='networkidle')
        page.evaluate(CAPTION,'课程设计任务 6。正式知识库包含四类文物，演示还能切换到 12 类全库。')
        page.wait_for_timeout(12_000)
        shared='乾隆金胎内填兼画珐琅盘的折沿开光和盘底开光分别画什么？'
        scenes=[
            ('direct','直接 LLM 问答只使用生成模型，本轮没有馆藏证据输入。'),
            ('bm25','BM25 按中文单字和相邻双字匹配，右边显示可追溯的引用。'),
            ('dense','向量 RAG 用中文嵌入检索语义相近的馆藏段落。'),
            ('hybrid','混合 RAG 用倒数排名融合两路候选，答案可回看原文。'),
        ]
        for method,caption in scenes:
            result=ask(page,shared,method,'main',caption,18)
            assert result['format_ok']
            if method != 'direct':
                assert result['status']=='answer' and any(
                    row['passage_id']=='npm-61397:desc' for row in result['evidence']
                )
        refusal=ask(page,'西周那件下半部有单面钻孔的玉斧实际称重多少克？','hybrid','main',
                    '拒答演示。尺寸有登记，实测重量缺资料，系统明确提示。',20)
        assert refusal['status']=='refuse', refusal['status']
        full=ask(page,'原来立在珐琅盆景上的那件翠玉白菜，菜叶顶端雕了哪两种昆虫？','hybrid','full',
                 '切换到 28,826 条全库，借助盆景这一线索区分同名的翠玉白菜。',23)
        assert full['scope']=='full' and full['status']=='answer' and any(
            row['doc_id']=='npm-3' for row in full['evidence']
        ), full['status']
        page.locator('#demo-caption').evaluate('(node)=>node.remove()')
        page.screenshot(path=ART/'prototype.png',full_page=True)
        closing_card(page,stats)
        page.wait_for_timeout(max(23_000,int((188-(time.monotonic()-begin))*1000)))
        recording=page.video
        context.close()
        browser.close()
        webm=recording.path()
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    destination=ART/'task6-demo.mp4'
    subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(webm),'-c:v','libx264','-preset','fast',
                    '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],check=True)
    print(destination)


if __name__=='__main__':
    main()
