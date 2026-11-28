pub const PAGE: &str = r##"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llmS</title>
<style>
  :root{
    color-scheme:dark;
    --bg:#0d0d0d; --bg2:#0a0a0a; --sidebar:#1c1c1c; --surface:#202020; --surface2:#2a2a2a;
    --line:#3a3a3a; --line2:#262626; --text:#fafafa; --muted:#a3a3a3; --dim:#737373;
    --accent:#fafafa; --accent2:#e5e5e5; --accent-soft:rgba(255,255,255,.08);
    --success:#4ade80; --warning:#fbbf24; --danger:#f87171; --user:#181818; --code:#1a1a1a;
    --primary:#e5e5e5; --on-primary:#171717;
    --shadow:0 18px 50px rgba(0,0,0,.45);
  }
  body.light{
    color-scheme:light;
    --bg:#fafafa; --bg2:#f5f5f5; --sidebar:#f9f9f9; --surface:#f9f9f9; --surface2:#e9e9e9;
    --line:#d4d4d4; --line2:#e5e5e5; --text:#0a0a0a; --muted:#737373; --dim:#a3a3a3;
    --accent:#171717; --accent2:#000000; --accent-soft:rgba(0,0,0,.06);
    --success:#16a34a; --warning:#b45309; --danger:#dc2626; --user:#f3f3f3; --code:#f5f5f5;
    --primary:#171717; --on-primary:#fafafa;
    --shadow:0 18px 45px rgba(30,40,80,.12);
  }
  *{box-sizing:border-box}
  html,body{height:100%}
  body{
    margin:0;display:flex;overflow:hidden;background:var(--bg);color:var(--text);
    font:15px/1.6 "Segoe UI Variable","Segoe UI","Microsoft YaHei UI","Microsoft YaHei",sans-serif;
    -webkit-font-smoothing:antialiased;
  }
  button,input,select,textarea{font:inherit;color:inherit}
  ::selection{background:var(--accent-soft)}
  ::-webkit-scrollbar{width:8px;height:8px}
  ::-webkit-scrollbar-thumb{background:var(--line);border-radius:8px}
  ::-webkit-scrollbar-thumb:hover{background:var(--dim)}
  ::-webkit-scrollbar-track{background:transparent}

  aside{
    width:288px;flex:none;display:flex;flex-direction:column;background:var(--sidebar);
    border:1px solid var(--line2);border-radius:16px;margin:8px;height:calc(100vh - 16px);
    padding:16px 10px 10px;gap:6px;
  }
  .brand{display:flex;align-items:center;gap:10px;padding:0 6px 12px}
  .mark{
    width:34px;height:34px;border-radius:50%;display:grid;place-items:center;
    background:var(--surface2);
    color:var(--text);font-weight:700;font-size:17px;
  }
  .brand .name{font-weight:600;font-size:15px;letter-spacing:.2px}
  .brand .sub{font-size:10px;color:var(--dim);margin-top:-1px}
  .brand .ver{margin-left:auto;font-size:10px;color:var(--dim)}
  .new{
    display:flex;align-items:center;gap:8px;justify-content:flex-start;
    height:36px;border-radius:8px;border:1px solid transparent;
    background:transparent;
    color:var(--text);font-weight:500;font-size:14px;padding:0 10px;cursor:pointer;
    transition:background .15s,border-color .15s;
  }
  .new:hover{background:var(--surface2)}
  .new:active{background:var(--line2)}
  .section{
    display:flex;align-items:center;justify-content:space-between;
    font-size:12px;color:var(--dim);padding:14px 6px 4px;
  }
  .search{
    width:100%;height:34px;border-radius:8px;border:1px solid transparent;
    background:var(--surface2);padding:0 10px;outline:none;font-size:13px;color:var(--text);
  }
  .search::placeholder{color:var(--dim)}
  .search:focus{border-color:var(--line);background:var(--surface)}
  .list{display:flex;flex-direction:column;gap:3px;overflow-y:auto;padding-right:2px}
  .list.grow{flex:1;min-height:80px}
  .line{
    display:flex;align-items:center;gap:8px;padding:8px 9px;border-radius:8px;
    font-size:13px;color:var(--muted);
  }
  .line:hover{background:var(--surface2)}
  .line .tag{margin-left:auto;font-size:11px;color:var(--dim)}
  .model{
    display:flex;align-items:center;gap:9px;padding:8px 9px;border-radius:10px;
    cursor:pointer;border:1px solid transparent;transition:background .13s,border-color .13s;
  }
  .model:hover{background:var(--surface2)}
  .model.active{background:var(--surface2);border-color:var(--line)}
  .avatar{
    width:28px;height:28px;flex:none;border-radius:8px;display:grid;place-items:center;
    font-weight:600;font-size:12px;background:var(--surface2);color:var(--muted);
  }
  .model .meta{min-width:0;flex:1}
  .model .mid{font-size:14px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .model .msub{font-size:11px;color:var(--dim);margin-top:-2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .dot{width:6px;height:6px;border-radius:50%;background:var(--dim);display:inline-block;flex:none}
  .dot.ok{background:var(--success)}
  .dot.acc{background:var(--text)}
  .foot{
    display:flex;align-items:center;gap:7px;padding:8px 4px 0;border-top:1px solid var(--line2);
    font-size:11.5px;color:var(--dim);
  }
  .foot .spacer{flex:1}
  .icon{
    width:24px;height:24px;border-radius:7px;border:0;background:transparent;color:var(--dim);
    display:grid;place-items:center;cursor:pointer;text-decoration:none;font-size:13px;
  }
  .icon:hover{background:var(--surface2);color:var(--text)}

  main{flex:1;min-width:0;display:flex;flex-direction:column;background:var(--bg)}
  header{
    height:56px;flex:none;display:flex;align-items:center;gap:12px;padding:0 22px;
    border-bottom:1px solid var(--line2);
  }
  header .title{font-size:18px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  header .subtitle{font-size:12px;color:var(--dim);margin-top:-2px}
  .status{
    margin-left:auto;display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);
    background:var(--surface2);border-radius:14px;padding:5px 11px;
  }
  .status.busy .dot{animation:pulse 1.2s ease-in-out infinite}
  @keyframes pulse{0%,100%{opacity:.45;transform:scale(.85)}50%{opacity:1;transform:scale(1.1)}}

  .log{flex:1;overflow-y:auto;padding:28px 26px 8px;scroll-behavior:smooth}
  .wrap{max-width:768px;margin:0 auto;display:flex;flex-direction:column;gap:32px}
  .msg{display:flex;gap:10px;align-items:flex-start}
  .msg.user{justify-content:flex-end}
  .msg.user .avatar{border-radius:50%;background:var(--surface2);color:var(--muted);font-size:11px}
  .msg.ai .avatar{border-radius:8px;background:var(--primary);color:var(--on-primary)}
  .bubble{
    max-width:76%;background:var(--user);border-radius:16px;padding:10px 15px;
    font-size:16px;line-height:1.55;white-space:pre-wrap;word-break:break-word;
  }
  .body{flex:1;min-width:0;font-size:16px;line-height:1.55;padding-top:2px}
  .body p{margin:0 0 10px}
  .body h2,.body h3,.body h4{margin:16px 0 6px;line-height:1.35}
  .body h2{font-size:20px}.body h3{font-size:18px}.body h4{font-size:16.5px}
  .body code{
    font-family:"Cascadia Mono","Consolas","Microsoft YaHei UI",monospace;font-size:14px;
    background:var(--surface2);padding:1px 5px;border-radius:5px;
  }
  pre{
    margin:8px 0 12px;background:var(--code);border:1px solid var(--line2);border-radius:10px;
    overflow:hidden;
  }
  .codebar{
    display:flex;align-items:center;justify-content:space-between;padding:5px 10px 4px;
    font-size:9.5px;color:var(--dim);border-bottom:1px solid var(--line2);
  }
  .codebar button{
    border:0;background:transparent;color:var(--dim);cursor:pointer;font-size:9.5px;padding:2px 4px;border-radius:4px;
  }
  .codebar button:hover{background:var(--surface2);color:var(--text)}
  pre code{
    display:block;padding:10px 12px;overflow-x:auto;background:transparent!important;
    font-family:"Cascadia Mono","Consolas","Microsoft YaHei UI",monospace;font-size:14px;line-height:1.55;
    white-space:pre;
  }
  .li{display:flex;gap:8px;margin:3px 0}
  .li i{width:5px;height:5px;border-radius:50%;background:var(--muted);margin-top:8px;flex:none}
  details.think{
    margin:2px 0 8px;border-radius:9px;background:var(--surface2);
    border:1px solid var(--line2);font-size:12px;color:var(--dim);
  }
  body.light details.think{background:rgba(0,0,0,.03)}
  details.think summary{
    cursor:pointer;padding:7px 10px;font-size:12px;color:var(--dim);user-select:none;
    list-style:none;
  }
  details.think summary::-webkit-details-marker{display:none}
  details.think summary::before{content:"›";display:inline-block;margin-right:6px;transition:transform .15s}
  details.think[open] summary::before{transform:rotate(90deg)}
  details.think .content{padding:0 12px 10px;white-space:pre-wrap;line-height:1.6}
  .meta{display:flex;align-items:center;gap:6px;margin-top:10px;font-size:12px;color:var(--dim)}
  .chip{background:var(--surface2);border-radius:6px;padding:2px 7px}
  .actions{margin-left:auto;display:flex;gap:2px}
  .actions button{
    border:0;background:transparent;color:var(--dim);font-size:12px;cursor:pointer;
    padding:2px 6px;border-radius:5px;
  }
  .actions button:hover{background:var(--surface2);color:var(--text)}
  .err{color:var(--danger)}
  .dim{color:var(--dim)}

  footer{padding:10px 22px 12px;flex:none}
  .composer{
    max-width:720px;margin:0 auto;background:var(--surface);border:1px solid var(--line2);
    border-radius:24px;padding:10px 14px;box-shadow:var(--shadow);transition:border-color .15s;
  }
  .composer:focus-within{border-color:var(--line)}
  textarea{
    width:100%;min-height:26px;max-height:160px;resize:none;border:0;outline:none;background:transparent;
    font-size:16px;line-height:1.55;padding:2px 0;
  }
  textarea::placeholder{color:var(--dim)}
  .tools{display:flex;align-items:center;gap:9px;margin-top:5px}
  .modelpick{
    display:flex;align-items:center;gap:6px;background:var(--surface2);border:1px solid var(--line2);
    border-radius:8px;padding:4px 9px;
  }
  .modelpick select{
    border:0;outline:none;background:transparent;font-size:12px;color:var(--muted);
    max-width:250px;cursor:pointer;
  }
  .modelpick select option{background:var(--surface);color:var(--text)}
  .hint{font-size:11px;color:var(--dim)}
  .send{
    margin-left:auto;width:36px;height:36px;border-radius:50%;border:0;cursor:pointer;
    background:var(--primary);color:var(--on-primary);
    font-size:16px;font-weight:700;display:grid;place-items:center;flex:none;
    transition:transform .1s,opacity .15s;
  }
  .send:hover{transform:translateY(-1px)}
  .send:disabled{opacity:.35;cursor:default;transform:none}
  .send.stop{background:var(--surface2);color:var(--text)}
  .hints{max-width:720px;margin:6px auto 0;display:flex;font-size:11px;color:var(--dim)}
  .hints span:last-child{margin-left:auto}
  .empty{
    height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
    gap:6px;padding-bottom:40px;text-align:center;
  }
  .empty .orb{display:none}
  .empty h1{font-size:30px;margin:0;font-weight:600}
  .empty p{margin:0;color:var(--muted);font-size:14px}
  @media(max-width:820px){
    aside{display:none}
    .log{padding:18px 14px}
    .bubble{max-width:88%}
  }
</style>
</head>
<body>
<aside>
  <div class="brand">
    <div class="mark">L</div>
    <div>
      <div class="name">llmS</div>
      <div class="sub">本地多线路推理</div>
    </div>
    <div class="ver">v0.1</div>
  </div>
  <button id="newchat" class="new">＋ 新建对话</button>
  <div class="section"><span>线路</span><span id="linecount"></span></div>
  <div id="lines" class="list"></div>
  <div class="section"><span>模型</span><span id="modelcount"></span></div>
  <input id="filter" class="search" placeholder="搜索模型">
  <div id="models" class="list grow"></div>
  <div class="foot">
    <span class="dot ok"></span>
    <span id="endpoint">127.0.0.1</span>
    <span class="spacer"></span>
    <button id="theme" class="icon" title="切换主题">☾</button>
    <a class="icon" href="/v1/models" target="_blank" title="查看模型 JSON">⤴</a>
  </div>
</aside>
<main>
  <header>
    <div style="min-width:0">
      <div id="title" class="title">新对话</div>
      <div id="subtitle" class="subtitle">选择一个模型开始</div>
    </div>
    <div id="status" class="status"><span id="statusdot" class="dot ok"></span><span id="statustext">就绪</span></div>
  </header>
  <div id="log" class="log"><div class="wrap"></div></div>
  <footer>
    <div class="composer">
      <textarea id="input" rows="1" placeholder="输入消息，Enter 发送…"></textarea>
      <div class="tools">
        <span class="modelpick"><span class="dot acc"></span><select id="pick"></select></span>
        <span class="hint">Enter 发送 · Shift+Enter 换行</span>
        <button id="send" class="send" title="发送">↑</button>
      </div>
    </div>
    <div class="hints"><span>本地模型 · 数据不出这台机器</span><span id="footerendpoint"></span></div>
  </footer>
</main>
<script>
const $ = s => document.querySelector(s);
const logEl = $('#log'), wrap = document.querySelector('#log .wrap');
const input = $('#input'), sendBtn = $('#send'), pick = $('#pick');
let models = [], history = [], controller = null;

function esc(s){
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function inlineMd(s){
  let h = esc(s);
  h = h.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  h = h.replace(/`([^`]+)`/g, '<code>$1</code>');
  h = h.replace(/^### (.*)$/gm, '<h4>$1</h4>');
  h = h.replace(/^## (.*)$/gm, '<h3>$1</h3>');
  h = h.replace(/^# (.*)$/gm, '<h2>$1</h2>');
  h = h.replace(/^[-*] (.*)$/gm, '<div class="li"><i></i><span>$1</span></div>');
  h = h.replace(/<br>\s*(?=<div class="li">)/g, '');
  h = h.replace(/(<\/div>)\s*<br>/g, '$1');
  h = h.replace(/\n/g, '<br>');
  return h;
}

function md(text){
  let out = '', last = 0;
  const re = /```([^\n]*)\n([\s\S]*?)```/g;
  let m;
  while ((m = re.exec(text))) {
    out += inlineMd(text.slice(last, m.index));
    out += '<pre><div class="codebar"><span>' + esc(m[1] || 'code') +
      '</span><button data-copy>复制</button></div><code>' + esc(m[2]) + '</code></pre>';
    last = re.lastIndex;
  }
  out += inlineMd(text.slice(last));
  return out;
}

function scrollBottom(){
  logEl.scrollTop = logEl.scrollHeight;
}

function setStatus(text, busy){
  $('#statustext').textContent = text;
  const st = $('#status');
  st.classList.toggle('busy', !!busy);
  const dot = $('#statusdot');
  dot.className = 'dot ' + (busy ? 'acc' : 'ok');
}

function setTitle(text){
  const t = text.length > 22 ? text.slice(0, 22) + '…' : text;
  $('#title').textContent = t;
}

function addUser(text){
  const empty = wrap.querySelector('.empty');
  if (empty) empty.remove();
  const row = document.createElement('div');
  row.className = 'msg user';
  row.innerHTML = '<div class="bubble"></div><div class="avatar">你</div>';
  row.querySelector('.bubble').textContent = text;
  wrap.appendChild(row);
  scrollBottom();
}

function addAI(){
  const row = document.createElement('div');
  row.className = 'msg ai';
  row.innerHTML =
    '<div class="avatar">L</div>' +
    '<div class="body">' +
      '<details class="think" hidden><summary>思考过程</summary><div class="content"></div></details>' +
      '<div class="content"></div>' +
      '<div class="meta" hidden><span class="chip tok"></span><span class="chip tps"></span><span class="chip secs"></span>' +
      '<span class="actions"><button data-copy>复制</button></span></div>' +
    '</div>';
  wrap.appendChild(row);
  scrollBottom();
  return {
    think: row.querySelector('details.think'),
    thinkBody: row.querySelector('details.think .content'),
    body: row.querySelector('.body > .content'),
    meta: row.querySelector('.meta')
  };
}

function renderModels(){
  const q = $('#filter').value.trim().toLowerCase();
  const box = $('#models');
  box.innerHTML = '';
  models.forEach(m => {
    if (q && !m.id.toLowerCase().includes(q)) return;
    const el = document.createElement('div');
    el.className = 'model' + (pick.value === m.id ? ' active' : '');
    const initial = (m.id[0] || '?').toUpperCase();
    el.innerHTML =
      '<div class="avatar">' + esc(initial) + '</div>' +
      '<div class="meta"><div class="mid">' + esc(m.id) + '</div>' +
      '<div class="msub">' + (m.size ? (m.size / 1073741824).toFixed(1) + ' GB · ' : '') + esc(m.owned_by || '') + '</div></div>';
    el.onclick = () => {
      pick.value = m.id;
      $('#subtitle').textContent = m.id + ' · ' + (m.owned_by || '');
      renderModels();
    };
    box.appendChild(el);
  });
  $('#modelcount').textContent = models.length;
}

function renderLines(lines){
  const box = $('#lines');
  box.innerHTML = '';
  lines.forEach(l => {
    const el = document.createElement('div');
    el.className = 'line';
    el.innerHTML = '<span class="dot ' + (l.exists ? 'ok' : '') + '"></span><span>' + esc(l.name) +
      (l.default ? ' <span class="dim">默认</span>' : '') + '</span><span class="tag">' + l.bound + ' 模型</span>';
    box.appendChild(el);
  });
  $('#linecount').textContent = lines.length;
}

async function boot(){
  try {
    const [lm, mv] = await Promise.all([
      fetch('/lines').then(r => r.json()),
      fetch('/v1/models').then(r => r.json())
    ]);
    models = mv.data || [];
    pick.innerHTML = '';
    models.forEach(m => {
      const o = document.createElement('option');
      o.value = m.id;
      o.textContent = m.id;
      pick.appendChild(o);
    });
    if (models.length) {
      const line = models[0].owned_by || '';
      $('#subtitle').textContent = models[0].id + ' · ' + line;
    }
    renderLines(lm.lines || []);
    renderModels();
    $('#endpoint').textContent = location.host;
    $('#footerendpoint').textContent = location.origin + '/v1';
  } catch (e) {
    $('#subtitle').textContent = '加载失败：' + e.message;
  }
}

async function sendMsg(){
  const text = input.value.trim();
  if (!text || !pick.value || controller) return;
  input.value = '';
  input.style.height = 'auto';
  history.push({role: 'user', content: text});
  addUser(text);
  setTitle(text);
  const ai = addAI();
  setStatus('生成中', true);
  updateSend();
  controller = new AbortController();
  updateSend();
  let content = '', reasoning = '';
  try {
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      signal: controller.signal,
      body: JSON.stringify({
        model: pick.value,
        messages: history.slice(-20),
        stream: true,
        temperature: 0.8,
        max_tokens: 2048
      })
    });
    if (!res.ok) throw new Error(await res.text());
    const rd = res.body.getReader(), dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const {value, done} = await rd.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith('data:')) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') continue;
        let j;
        try { j = JSON.parse(payload); } catch { continue; }
        if (j.error) throw new Error(j.error.message || '后端错误');
        const d = j.choices && j.choices[0] && j.choices[0].delta;
        if (!d) continue;
        if (d.reasoning_content) {
          reasoning += d.reasoning_content;
          ai.think.hidden = false;
          ai.thinkBody.textContent = reasoning;
          if (!content) ai.think.open = true;
        }
        if (d.content) {
          content += d.content;
          ai.think.open = false;
          ai.body.innerHTML = md(content);
        }
        scrollBottom();
      }
    }
    if (!content) {
      ai.body.innerHTML = '<span class="dim">' + (reasoning ? '（仅思考，无正文）' : '（空回复）') + '</span>';
    }
    history.push({role: 'assistant', content});
  } catch (e) {
    if (e.name === 'AbortError') {
      if (!content) ai.body.innerHTML = '<span class="dim">已停止生成</span>';
    } else {
      ai.body.innerHTML = '<span class="err">错误：' + esc(e.message) + '</span>';
    }
  } finally {
    controller = null;
    setStatus('就绪', false);
    updateSend();
    input.focus();
    scrollBottom();
  }
}

function updateSend(){
  sendBtn.textContent = controller ? '■' : '↑';
  sendBtn.classList.toggle('stop', !!controller);
  sendBtn.disabled = !controller && (!input.value.trim() || !pick.value);
}

sendBtn.onclick = () => {
  if (controller) controller.abort();
  else sendMsg();
};

input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(160, input.scrollHeight) + 'px';
  updateSend();
});

input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (!controller) sendMsg();
  }
});

pick.onchange = () => {
  const m = models.find(x => x.id === pick.value);
  if (m) $('#subtitle').textContent = m.id + ' · ' + (m.owned_by || '');
  renderModels();
};

$('#filter').addEventListener('input', renderModels);

$('#newchat').onclick = () => {
  history = [];
  wrap.innerHTML = '<div class="empty">' +
    '<div class="orb">L</div><h1>开始新的对话</h1><p>本地模型 · 数据不出这台机器</p></div>';
  $('#title').textContent = '新对话';
  const m = models.find(x => x.id === pick.value);
  if (m) $('#subtitle').textContent = m.id + ' · ' + (m.owned_by || '');
  input.focus();
};

logEl.addEventListener('click', e => {
  const btn = e.target.closest('[data-copy]');
  if (!btn) return;
  const pre = btn.closest('pre');
  const text = pre ? pre.querySelector('code').innerText :
    (btn.closest('.body') ? btn.closest('.body').querySelector('.content').innerText : '');
  navigator.clipboard.writeText(text).then(() => {
    const old = btn.textContent;
    btn.textContent = '已复制';
    setTimeout(() => { btn.textContent = old; }, 1200);
  });
});

// 主题键名保持 llamaline-theme 不变，避免升级后丢失用户已保存的主题设置
const savedTheme = localStorage.getItem('llamaline-theme');
if (savedTheme === 'light') document.body.classList.add('light');
if (new URLSearchParams(location.search).get('theme') === 'light') document.body.classList.add('light');
$('#theme').onchange = null;
$('#theme').onclick = () => {
  document.body.classList.toggle('light');
  localStorage.setItem('llamaline-theme', document.body.classList.contains('light') ? 'light' : 'dark');
  $('#theme').textContent = document.body.classList.contains('light') ? '☀' : '☾';
};
$('#theme').textContent = document.body.classList.contains('light') ? '☀' : '☾';

wrap.innerHTML = '<div class="empty"><div class="orb">L</div><h1>开始新的对话</h1>' +
  '<p>本地模型 · 数据不出这台机器</p></div>';
boot();
input.focus();

// 视觉演示：/ ?demo=1
if (location.search.includes('demo=1')) {
  setTimeout(() => {
    addUser('帮我看看这段代码有没有问题？');
    const ai = addAI();
    ai.think.hidden = false;
    ai.thinkBody.textContent = '先检查边界条件，再看资源释放。这里没有处理空输入，而且文件句柄没有关闭。';
    ai.think.open = false;
    ai.body.innerHTML = md(
      '这段代码有两个问题：\n\n' +
      '- 没有处理空输入\n' +
      '- 打开的文件句柄没有关闭\n\n' +
      '```rust\nfn load(path: &str) -> String {\n    std::fs::read_to_string(path).unwrap()\n}\n```\n\n' +
      '建议改成返回 `Result`，并显式处理错误。');
    ai.meta.hidden = false;
    ai.meta.querySelector('.tok').textContent = '128 tokens';
    ai.meta.querySelector('.tps').textContent = '96.4 tok/s';
    ai.meta.querySelector('.secs').textContent = '1.3s';
    setTitle('代码检查');
    scrollBottom();
  }, 80);
}
</script>
</body>
</html>"##;
