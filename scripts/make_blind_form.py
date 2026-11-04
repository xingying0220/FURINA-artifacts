#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把盲评包打成一个离线单文件 HTML 标注工具（无网络、无服务器）。

输入：eval_human/blind_rating_items.jsonl, blind_rating_manifest.json
输出：eval_human/blind_rating_form.html
"""
import json, os

D = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(D, "..", "eval_human")

items = [json.loads(l) for l in open(os.path.join(E, "blind_rating_items.jsonl"), encoding="utf-8") if l.strip()]
man = json.load(open(os.path.join(E, "blind_rating_manifest.json"), encoding="utf-8"))

# 题面里去掉 arm 字段，避免任何条件泄漏；批次信息单独给
payload_items = [{"id": it["item_id"], "o1": it["option_1"], "o2": it["option_2"]} for it in items]
payload = {"items": payload_items, "batches": man["batches"], "n": len(items)}

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>答案偏好盲评</title>
<style>
:root{--bg:#12151a;--card:#1b2028;--line:#2c333e;--fg:#e6e9ef;--dim:#98a2b3;--acc:#4d8dff;--ok:#31a86b;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:22px 20px 90px}
h1{font-size:19px;margin:0 0 4px}
.sub{color:var(--dim);font-size:13px;margin-bottom:18px}
.bar{position:fixed;left:0;right:0;bottom:0;background:#171c24;border-top:1px solid var(--line);padding:12px 20px;display:flex;gap:10px;align-items:center;justify-content:center;z-index:9}
.bar button{font:inherit;padding:9px 18px;border-radius:8px;border:1px solid var(--line);background:#232a34;color:var(--fg);cursor:pointer}
.bar button:hover{border-color:var(--acc)}
.bar .k{color:var(--dim);font-size:12px}
.q{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px;white-space:pre-wrap;font-size:13.5px;max-height:260px;overflow:auto}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.opt{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;white-space:pre-wrap;font-size:13.5px;height:calc(100vh - 300px);min-height:320px;overflow:auto}
.opt h3{margin:0 0 8px;font-size:13px;color:var(--acc);letter-spacing:.4px}
.meta{display:flex;justify-content:space-between;color:var(--dim);font-size:12.5px;margin-bottom:10px}
.prog{height:4px;background:#232a34;border-radius:2px;flex:1;max-width:260px;overflow:hidden}
.prog>i{display:block;height:100%;background:var(--acc);width:0}
.pg{max-width:720px;margin:0 auto}
.pg h2{font-size:16px;margin:0 0 10px}
.pg p,.pg li{color:#c7ced9;font-size:13.5px}
.pg input{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:#232a34;color:var(--fg);width:220px}
.pg select{font:inherit;padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:#232a34;color:var(--fg)}
.pg button.start{margin-top:14px;font:inherit;padding:10px 22px;border-radius:8px;border:0;background:var(--acc);color:#fff;cursor:pointer}
.hint{color:var(--dim);font-size:12px;margin-top:8px}
.done{text-align:center;padding:60px 0}
.done h2{color:var(--ok)}
.done a{color:var(--acc)}
</style></head><body>
<div class="wrap">
  <div id="start" class="pg">
    <h1>答案偏好盲评</h1>
    <div class="sub">同一道编程问题的两份答案，选出你更愿意采纳的那份。</div>
    <h2>怎么判</h2>
    <ul>
      <li>只看<b>答案本身</b>能否解决提问者的具体问题：根因是否正确、方案能否落地、API/参数是否准确。</li>
      <li>两份答案可能都一般，也可能都不错；请<b>横向比出更好的一份</b>，不要给绝对分。</li>
      <li>答案长短不一；请按<b>能否解决问题</b>判断，不要把篇幅当作质量信号。</li>
      <li>确实无法分出高下时选「基本相当」；与题目无关或明显残缺时选「都无法判断」。</li>
      <li>不要猜测答案来源，也不要使用搜索——凭你的技术判断即可。</li>
    </ul>
    <p>快捷键：<b>1</b> 左边更好 · <b>2</b> 右边更好 · <b>3</b> 基本相当 · <b>4</b> 都无法判断 · <b>←</b> 上一题</p>
    <p>
      <input id="who" placeholder="你的标注者 ID（如 zhang）">
      <select id="batch"></select>
    </p>
    <button class="start" onclick="begin()">开始标注</button>
    <div class="hint">进度自动保存在本机浏览器；每 20 题建议点一次「导出结果」以免意外丢失。</div>
  </div>

  <div id="main" style="display:none">
    <div class="meta"><span id="pos"></span><span id="armhint"></span></div>
    <div class="q" id="q"></div>
    <div class="cols">
      <div class="opt"><h3>选项 1</h3><div id="o1"></div></div>
      <div class="opt"><h3>选项 2</h3><div id="o2"></div></div>
    </div>
  </div>

  <div id="done" style="display:none" class="done">
    <h2>标注完成</h2>
    <p id="doneInfo"></p>
    <p><a href="#" onclick="exportJSON();return false">导出结果 JSON</a></p>
  </div>
</div>

<div class="bar" id="bar" style="display:none">
  <button onclick="choose('option_1')">1 · 左更好</button>
  <button onclick="choose('option_2')">2 · 右更好</button>
  <button onclick="choose('tie')">3 · 基本相当</button>
  <button onclick="choose('unclear')">4 · 都无法判断</button>
  <div class="prog"><i id="pi"></i></div>
  <span class="k" id="cnt"></span>
  <button onclick="exportJSON()">导出结果</button>
</div>

<script>
const DATA = __PAYLOAD__;
const LS = 'blind_rating_v1';
let st = {who:'', batch:'', idx:0, ans:{}, ids:[]};

function loadState(){
  try{ const s = JSON.parse(localStorage.getItem(LS)||'{}'); if(s.who&&s.batch) st=Object.assign(st,s);}catch(e){}
}
function saveState(){ localStorage.setItem(LS, JSON.stringify(st)); }

function initBatches(){
  const sel = document.getElementById('batch');
  DATA.batches.forEach(b=>{ const o=document.createElement('option'); o.value=b.batch; o.textContent=b.batch+'（'+b.n+' 题）'; sel.appendChild(o); });
}

function begin(){
  const who = document.getElementById('who').value.trim();
  const batch = document.getElementById('batch').value;
  if(!who){ alert('请填写标注者 ID'); return; }
  st.who=who; st.batch=batch;
  const man = DATA.batches.find(b=>b.batch===batch);
  st.ids = man ? man.item_ids : [];
  st.idx = 0; st.ans = {};
  saveState(); render();
}

function itemById(id){ return DATA.items.find(x=>x.id===id); }

function render(){
  document.getElementById('start').style.display='none';
  document.getElementById('bar').style.display='flex';
  if(st.idx >= st.ids.length){ finish(); return; }
  document.getElementById('main').style.display='block';
  document.getElementById('done').style.display='none';
  const it = itemById(st.ids[st.idx]);
  document.getElementById('pos').textContent = `第 ${st.idx+1} / ${st.ids.length} 题 · ${it.id}`;
  document.getElementById('armhint').textContent = `批次 ${st.batch} · 标注者 ${st.who}`;
  const parts = split(it.o1);
  document.getElementById('q').textContent = parts.q;
  document.getElementById('o1').textContent = parts.a;
  document.getElementById('o2').textContent = split(it.o2).a;
  document.getElementById('cnt').textContent = st.idx + '/' + st.ids.length;
  document.getElementById('pi').style.width = (100*st.idx/st.ids.length).toFixed(1)+'%';
}

function split(text){
  const M = '\\n\\nAnswer:\\n';  // 长度 10（2 换行 + 'Answer:' + 换行）
  const i = text.indexOf(M);
  if(i<0) return {q:text, a:text};
  return {q:text.slice(0,i), a:text.slice(i+M.length)};
}

function choose(v){
  if(st.idx >= st.ids.length) return;
  st.ans[st.ids[st.idx]] = {chosen:v, ts:Date.now()};
  saveState();
  st.idx++; render();
}
function back(){ if(st.idx>0){ st.idx--; render(); } }

function finish(){
  document.getElementById('main').style.display='none';
  document.getElementById('done').style.display='block';
  document.getElementById('doneInfo').textContent = `共 ${Object.keys(st.ans).length} 题已标注（${st.batch} · ${st.who}）——请点「导出结果 JSON」并回传。`;
  document.getElementById('cnt').textContent = st.ids.length+'/'+st.ids.length;
  document.getElementById('pi').style.width='100%';
}

function exportJSON(){
  const out = {annotator: st.who, batch: st.batch, exported_at: new Date().toISOString(),
               n_done: Object.keys(st.ans).length, judgments: Object.entries(st.ans).map(([id,a])=>({item_id:id, chosen:a.chosen, ts:a.ts}))};
  const blob = new Blob([JSON.stringify(out,null,1)],{type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `blind_${st.who}_${st.batch}.json`;
  a.click();
}

document.addEventListener('keydown', e=>{
  if(document.getElementById('bar').style.display==='none') return;
  if(e.key==='1') choose('option_1');
  else if(e.key==='2') choose('option_2');
  else if(e.key==='3') choose('tie');
  else if(e.key==='4') choose('unclear');
  else if(e.key==='ArrowLeft') back();
});

loadState(); initBatches();
if(st.who && st.batch) { document.getElementById('who').value=st.who; document.getElementById('batch').value=st.batch; }
</script></body></html>
"""

html = HTML.replace(
    "__PAYLOAD__",
    json.dumps(payload, ensure_ascii=False)
    .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))
out = os.path.join(E, "blind_rating_form.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print(f"[form] wrote {out} ({os.path.getsize(out)/1024:.0f} KB), items={len(items)}")
print("[form] batches:", [b["batch"] + f"({b['n']})" for b in man["batches"]])
print("[form] NOTE: 本文件不含 condition 标签；答案解析在 blind_rating_key.jsonl，不要交给标注者")
