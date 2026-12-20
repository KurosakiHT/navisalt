#ifndef NAVISALT_WEBUI_HTML_HPP
#define NAVISALT_WEBUI_HTML_HPP

namespace navisalt {

// Self-contained Salt & Basalt asymmetric workbench WebUI served at GET /.
// Kept under 16 KiB so C++20 builds stay clean under -Woverlength-strings.
inline constexpr const char* kWebUiHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>navisalt</title>
<style>
:root{
  --basalt:#171B20;
  --slate:#20262D;
  --code:#11151A;
  --line:#2C343E;
  --salt:#E8ECEF;
  --mist:#8C99A6;
  --cobalt:#4C9AFF;
  --kelp:#3FB984;
  --rust:#E06C75;
  --sans:'Inter','Cantarell','Noto Sans',system-ui,-apple-system,sans-serif;
  --mono:'JetBrains Mono','IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
}
*,*::before,*::after{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--basalt);color:var(--salt);font:15px/1.62 var(--sans);-webkit-font-smoothing:antialiased}
button,input,select,textarea{font:inherit;color:inherit}
:focus-visible{outline:2px solid var(--cobalt);outline-offset:2px}
.shell{display:grid;grid-template-columns:256px minmax(0,1fr);height:100vh;height:100dvh;overflow:hidden}
.rail{background:var(--slate);border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0;overflow-y:auto;padding:18px 16px;gap:0}
.rail-sec{padding:14px 0;border-bottom:1px solid var(--line)}
.rail-sec:first-child{padding-top:0}
.rail-sec:last-child{border-bottom:0;margin-top:auto;padding-bottom:0}
.brand-row{display:flex;align-items:center;justify-content:space-between;gap:8px}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:16px;letter-spacing:-0.01em}
.dot{width:8px;height:8px;border-radius:50%;background:var(--mist);flex:none}
.dot.ok{background:var(--kelp)}
.dot.err{background:var(--rust)}
.dot.live{background:var(--cobalt);animation:pulse 1.1s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
.model-name{margin-top:6px;font-size:13px;color:var(--mist);word-break:break-word}
.sec-title{margin:0 0 10px;font-size:13px;font-weight:600;color:var(--salt)}
.stat-row{display:flex;justify-content:space-between;align-items:baseline;font-size:13px;padding:3px 0;gap:10px}
.stat-k{color:var(--mist)}
.stat-v{font-family:var(--mono);font-size:12.5px;font-variant-numeric:tabular-nums;color:var(--salt)}
.stat-v.ok{color:var(--kelp)}
.stat-v.warn{color:var(--rust)}
.field{display:flex;flex-direction:column;gap:5px;margin-bottom:11px;font-size:13px;color:var(--mist)}
.field:last-child{margin-bottom:0}
.field-row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.field input[type="number"],.field input[type="password"],.field select,.field textarea{width:100%;background:var(--basalt);border:1px solid var(--line);border-radius:6px;padding:6px 9px;font-size:13.5px;color:var(--salt)}
.field input[type="number"]{font-family:var(--mono);font-variant-numeric:tabular-nums}
.field textarea{resize:vertical;min-height:64px;line-height:1.45}
.check-row{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--salt);cursor:pointer;margin-top:4px}
.check-row input{accent-color:var(--cobalt);width:15px;height:15px;margin:0}
.server-ro{margin-top:10px;padding-top:8px;border-top:1px solid var(--line)}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:7px 13px;border-radius:6px;border:1px solid var(--line);background:var(--basalt);color:var(--salt);font-size:13.5px;font-weight:500;cursor:pointer}
.btn:hover{border-color:var(--mist)}
.btn-full{width:100%}
.btn-send{background:var(--cobalt);border-color:var(--cobalt);color:#09111B;font-weight:600;padding:9px 18px}
.btn-send:hover{filter:brightness(1.06)}
.btn-stop{background:var(--rust);border-color:var(--rust);color:#1B0B0D;font-weight:600;padding:9px 18px}
.btn-close{display:none;padding:3px 9px;font-size:12.5px}
.chats-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px}
.chats-head .sec-title{margin:0}
.btn-new{padding:3px 9px;font-size:12.5px}
.chat-list{display:flex;flex-direction:column;gap:4px;max-height:180px;overflow-y:auto}
.chat-item{display:flex;align-items:center;gap:4px;border-left:2px solid transparent;border-radius:0 5px 5px 0;padding:1px 2px 1px 6px}
.chat-item.active{background:var(--basalt);border-left-color:var(--cobalt)}
.chat-item:hover{background:var(--basalt)}
.chat-sel{flex:1;min-width:0;text-align:left;background:transparent;border:0;padding:5px 2px;font-size:13px;color:var(--salt);cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chat-item:not(.active) .chat-sel{color:var(--mist)}
.chat-item:not(.active):hover .chat-sel{color:var(--salt)}
.chat-del{flex:none;background:transparent;border:0;color:var(--mist);cursor:pointer;padding:2px 6px;font-size:14px;line-height:1;border-radius:4px}
.chat-del:hover{color:var(--rust)}
.main{display:flex;flex-direction:column;min-width:0;min-height:0;height:100%;overflow:hidden;position:relative}
.topbar{display:none;align-items:center;justify-content:space-between;gap:10px;padding:10px 14px;background:var(--slate);border-bottom:1px solid var(--line)}
.scrim{display:none;position:fixed;inset:0;background:rgba(9,12,16,.62);z-index:20}
.stream-pane{flex:1;min-height:0;overflow-y:auto;padding:32px 24px 18px}
.measure{max-width:72ch;margin:0 auto;display:flex;flex-direction:column;gap:24px}
.empty{padding:8vh 0 2vh}
.empty h1{margin:0 0 8px;font-size:26px;font-weight:600;letter-spacing:-0.02em;line-height:1.25}
.empty p{margin:0 0 22px;color:var(--mist);font-size:15px;max-width:54ch}
.starters{display:flex;flex-direction:column;gap:8px;max-width:56ch}
.starter{text-align:left;padding:11px 14px;border-radius:6px;border:1px solid var(--line);background:var(--slate);color:var(--salt);font-size:14px;cursor:pointer}
.starter:hover{border-color:var(--cobalt)}
.turn-user{align-self:stretch;background:var(--slate);border-left:2px solid var(--cobalt);border-radius:0 6px 6px 0;padding:11px 16px;white-space:pre-wrap;word-break:break-word}
.turn-asst{display:flex;flex-direction:column;gap:8px;word-break:break-word}
.asst-body{white-space:pre-wrap}
.asst-body p{margin:0 0 10px}
.asst-body p:last-child{margin-bottom:0}
.code-wrap{margin:10px 0;border:1px solid var(--line);border-radius:6px;background:var(--code);overflow:hidden}
.code-head{display:flex;align-items:center;justify-content:space-between;padding:5px 10px;border-bottom:1px solid var(--line);background:var(--slate);font-size:12px;color:var(--mist)}
.code-lang{font-family:var(--mono)}
.copy-btn{background:transparent;border:1px solid var(--line);border-radius:4px;padding:2px 8px;font-size:12px;color:var(--salt);cursor:pointer}
.copy-btn:hover{border-color:var(--cobalt)}
.code-wrap pre{margin:0;padding:12px 14px;overflow-x:auto;font:13.5px/1.55 var(--mono);white-space:pre}
.code-wrap pre code{background:none;padding:0;font:inherit}
.asst-body code{font:13.5px var(--mono);background:var(--code);border:1px solid var(--line);border-radius:4px;padding:1px 5px}
details.think{border-left:2px solid var(--line);padding:2px 0 2px 12px;margin:0 0 6px;color:var(--mist);font-size:13.5px}
details.think summary{cursor:pointer;font-weight:500;color:var(--mist);list-style:none}
details.think summary::-webkit-details-marker{display:none}
details.think summary::before{content:'+ ';font-family:var(--mono)}
details.think[open] summary::before{content:'- '}
.think-body{margin-top:6px;white-space:pre-wrap;line-height:1.55}
.meta{display:flex;flex-wrap:wrap;gap:14px;font-family:var(--mono);font-size:12px;font-variant-numeric:tabular-nums;color:var(--mist)}
.err-box{border-left:2px solid var(--rust);background:var(--slate);padding:10px 14px;border-radius:0 6px 6px 0;color:var(--rust);font-size:14px}
.composer-bar{border-top:1px solid var(--line);background:var(--basalt);padding:14px 24px 18px}
.composer{max-width:72ch;margin:0 auto;display:flex;gap:10px;align-items:flex-end;background:var(--slate);border:1px solid var(--line);border-radius:8px;padding:8px 8px 8px 12px}
.composer:focus-within{border-color:var(--cobalt)}
.composer textarea{flex:1;background:transparent;border:0;resize:none;min-height:42px;max-height:190px;padding:4px 0;line-height:1.5;outline:none}
.composer textarea::placeholder{color:var(--mist)}
.effort-sel{background:var(--basalt);border:1px solid var(--line);border-radius:6px;padding:8px 8px;font-size:13px;color:var(--mist);cursor:pointer;flex:none}
.effort-sel:hover{border-color:var(--mist);color:var(--salt)}
@media(max-width:819px){
  .shell{grid-template-columns:1fr}
  .topbar{display:flex}
  .btn-close{display:inline-flex}
  .rail{position:fixed;inset:0 auto 0 0;width:min(286px,86vw);z-index:30;transform:translateX(-100%);transition:transform .16s ease}
  .rail.open{transform:translateX(0)}
  .scrim.open{display:block}
  .stream-pane{padding:20px 14px 14px}
  .composer-bar{padding:10px 12px 14px}
}
@media(prefers-reduced-motion:reduce){
  .dot.live{animation:none}
  .rail{transition:none}
}
</style>
</head>
<body>
<div class="shell">
  <aside id="rail" class="rail" aria-label="Server controls">
    <div class="rail-sec">
      <div class="brand-row">
        <div class="brand"><span id="dot" class="dot" aria-hidden="true"></span>navisalt</div>
        <button id="closeRail" class="btn btn-close" type="button">Close</button>
      </div>
      <div id="modelName" class="model-name">Connecting to server...</div>
    </div>
    <div class="rail-sec">
      <div class="chats-head">
        <h2 class="sec-title">Chats</h2>
        <button id="newBtn" class="btn btn-new" type="button">+ New chat</button>
      </div>
      <div id="chatList" class="chat-list" role="list" aria-label="Chat sessions"></div>
    </div>
    <div class="rail-sec">
      <h2 class="sec-title">Memory</h2>
      <div class="stat-row"><span class="stat-k">RSS</span><span id="statRss" class="stat-v">-</span></div>
      <div class="stat-row"><span class="stat-k">Swap</span><span id="statSwap" class="stat-v">-</span></div>
      <div class="stat-row"><span class="stat-k">Evicted VRAM</span><span id="statEvict" class="stat-v">-</span></div>
    </div>
    <div class="rail-sec">
      <h2 class="sec-title">Sampling</h2>
      <div class="field-row">
        <label class="field">Temperature<input id="temp" type="number" step="0.05" min="0" max="2" value="0.70"></label>
        <label class="field">Max tokens<input id="maxTok" type="number" min="1" max="65536" value="2048"></label>
      </div>
      <label class="check-row"><input id="stream" type="checkbox" checked>Stream responses</label>
      <div class="server-ro">
        <div class="stat-row"><span class="stat-k">Server max_seq</span><span id="statMaxSeq" class="stat-v">-</span></div>
        <div class="stat-row"><span class="stat-k">Server top_p</span><span id="statTopP" class="stat-v">-</span></div>
        <div class="stat-row"><span class="stat-k">Server top_k</span><span id="statTopK" class="stat-v">-</span></div>
      </div>
    </div>
    <div class="rail-sec">
      <label class="field">System prompt<textarea id="sysPrompt" placeholder="Optional instructions for every turn"></textarea></label>
      <label class="field">API key<input id="apiKey" type="password" placeholder="Required only if server sets one" autocomplete="off"></label>
    </div>
  </aside>
  <div id="scrim" class="scrim"></div>
  <div class="main">
    <header class="topbar">
      <div class="brand"><span id="dotMob" class="dot" aria-hidden="true"></span>navisalt</div>
      <button id="openRail" class="btn" type="button">Controls</button>
    </header>
    <main id="scroll" class="stream-pane">
      <div id="chat" class="measure"></div>
    </main>
    <div class="composer-bar">
      <div class="composer">
        <textarea id="input" rows="1" placeholder="Write a message (Enter sends, Shift+Enter adds a newline)" aria-label="Message"></textarea>
        <select id="effort" class="effort-sel" aria-label="Reasoning effort" title="Reasoning effort">
          <option value="off">Off</option>
          <option value="low">Low</option>
          <option value="medium" selected>Medium</option>
          <option value="high">High</option>
        </select>
        <button id="sendBtn" class="btn btn-send" type="button">Send</button>
      </div>
    </div>
  </div>
</div>
<script>
const $ = id => document.getElementById(id);
const rail = $('rail'), scrim = $('scrim'), chatEl = $('chat'), chatListEl = $('chatList'), scrollEl = $('scroll'), inputEl = $('input'), sendBtn = $('sendBtn');
const STORE_KEY = 'navisalt_chats_v1';
const starters = [
  'Explain how a CPU L1 cache resolves a read miss.',
  'Write a C++20 lock-free single-producer ring buffer.',
  'Compare speculative decoding with standard autoregressive decode.'
];
let modelId = '', sessions = [], activeId = '', messages = [], ctrl = null, cfgInit = false, serverOk = false, serverMaxSeq = 0;

function makeId(){return 'c'+Date.now().toString(36)+Math.random().toString(36).slice(2,6);}
function makeSession(){return {id:makeId(),title:'New chat',updatedAt:Date.now(),messages:[]};}
function currentSession(){
  let s=sessions.find(x=>x.id===activeId);
  if(!s){s=makeSession();sessions.unshift(s);activeId=s.id;}
  return s;
}
function saveSessions(){
  try{localStorage.setItem(STORE_KEY,JSON.stringify({activeId,sessions}));}catch(_){}
}
function loadSessions(){
  try{
    const raw=localStorage.getItem(STORE_KEY);
    if(raw){
      const d=JSON.parse(raw);
      if(Array.isArray(d.sessions)&&d.sessions.length){
        sessions=d.sessions.filter(s=>s&&typeof s.id==='string'&&Array.isArray(s.messages));
        activeId=sessions.some(s=>s.id===d.activeId)?d.activeId:(sessions[0]?sessions[0].id:'');
      }
    }
  }catch(_){}
  if(!sessions.length){const s=makeSession();sessions=[s];activeId=s.id;}
  messages=currentSession().messages;
}
function renderSessionList(){
  chatListEl.innerHTML='';
  for(const s of sessions){
    const row=document.createElement('div');
    row.className='chat-item'+(s.id===activeId?' active':'');
    row.setAttribute('role','listitem');
    const btn=document.createElement('button');
    btn.type='button';btn.className='chat-sel';btn.textContent=s.title||'New chat';btn.title=s.title||'New chat';
    btn.onclick=()=>selectSession(s.id);
    const del=document.createElement('button');
    del.type='button';del.className='chat-del';del.textContent='\u00d7';del.setAttribute('aria-label','Delete chat');
    del.onclick=e=>{e.stopPropagation();deleteSession(s.id);};
    row.append(btn,del);
    chatListEl.appendChild(row);
  }
}
function renderActiveChat(){
  chatEl.innerHTML='';
  if(!messages.length){renderEmpty();return;}
  for(const m of messages){
    if(m.role==='user')addUserTurn(m.content);
    else{
      const ui=addAssistantTurn();
      renderAssistant(ui.body,m.content||'',!!m.expectThink);
      if(m.meta)ui.meta.textContent=m.meta;
    }
  }
  scrollEl.scrollTop=scrollEl.scrollHeight;
}
function selectSession(id){
  if(ctrl)ctrl.abort();
  const s=sessions.find(x=>x.id===id);
  if(!s)return;
  activeId=s.id;messages=s.messages;
  saveSessions();renderSessionList();renderActiveChat();setRail(false);inputEl.focus();
}
function newSession(){
  if(ctrl)ctrl.abort();
  const cur=currentSession();
  if(!cur.messages.length){setRail(false);inputEl.focus();return;}
  const s=makeSession();
  sessions.unshift(s);activeId=s.id;messages=s.messages;
  saveSessions();renderSessionList();renderActiveChat();setRail(false);inputEl.focus();
}
function deleteSession(id){
  if(id===activeId&&ctrl)ctrl.abort();
  const idx=sessions.findIndex(x=>x.id===id);
  if(idx===-1)return;
  sessions.splice(idx,1);
  if(!sessions.length){const s=makeSession();sessions=[s];activeId=s.id;}
  else if(id===activeId){activeId=sessions[Math.min(idx,sessions.length-1)].id;}
  messages=currentSession().messages;
  saveSessions();renderSessionList();renderActiveChat();
}

function esc(s){return s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function setDots(cls){$('dot').className='dot '+cls;$('dotMob').className='dot '+cls;}
function setRail(open){rail.classList.toggle('open',open);scrim.classList.toggle('open',open);}
function autoSize(){inputEl.style.height='auto';inputEl.style.height=Math.min(190,Math.max(42,inputEl.scrollHeight))+'px';}

function renderEmpty(){
  chatEl.innerHTML='';
  const box=document.createElement('section');
  box.className='empty';
  box.innerHTML='<h1>Local inference ready</h1><p>Start a conversation below, or adjust temperature and memory controls in the left rail.</p>';
  const list=document.createElement('div');
  list.className='starters';
  for(const text of starters){
    const b=document.createElement('button');
    b.type='button';b.className='starter';b.textContent=text;
    b.onclick=()=>{inputEl.value=text;autoSize();send();};
    list.appendChild(b);
  }
  box.appendChild(list);
  chatEl.appendChild(box);
}

function fmtMd(text){
  const parts=text.split(/(```[\s\S]*?```)/g);
  return parts.map(p=>{
    if(p.startsWith('```')&&p.endsWith('```')){
      const inner=p.slice(3,-3);
      const nl=inner.indexOf('\n');
      const lang=nl>0?inner.slice(0,nl).trim():'code';
      const body=nl>=0?inner.slice(nl+1):inner;
      return '<div class="code-wrap"><div class="code-head"><span class="code-lang">'+esc(lang||'code')+'</span><button type="button" class="copy-btn">Copy</button></div><pre><code>'+esc(body)+'</code></pre></div>';
    }
    return esc(p).replace(/`([^`\n]+)`/g,'<code>$1</code>');
  }).join('');
}

function renderAssistant(bodyEl, raw, expectThink){
  bodyEl.dataset.raw=raw;
  const prev=bodyEl.querySelector('details.think');
  const isOpen=prev?prev.open:false;
  let think='',ans=raw,closed=true;
  const open=raw.indexOf('<think>');
  const closeAny=raw.indexOf('</think>');
  if(open!==-1){
    const close=raw.indexOf('</think>',open+7);
    if(close!==-1){
      think=raw.slice(open+7,close).trim();
      ans=(raw.slice(0,open)+raw.slice(close+8)).replace(/^\s+/,'');
    }else{
      think=raw.slice(open+7);
      ans=raw.slice(0,open);
      closed=false;
    }
  }else if(closeAny!==-1){
    think=raw.slice(0,closeAny).trim();
    ans=raw.slice(closeAny+8).replace(/^\s+/,'');
  }else if(expectThink&&raw.length>0){
    think=raw;
    ans='';
    closed=false;
  }
  let html='';
  if(think){
    const lbl=closed?'Thought':'Thinking...';
    html+='<details class="think"'+(isOpen?' open':'')+'><summary>'+lbl+'</summary><div class="think-body">'+esc(think)+'</div></details>';
  }
  html+=fmtMd(ans);
  bodyEl.innerHTML=html||'<span style="color:var(--mist)">Waiting for first token...</span>';
}

function addUserTurn(text){
  const empty=chatEl.querySelector('.empty');if(empty)empty.remove();
  const el=document.createElement('div');
  el.className='turn-user';
  el.textContent=text;
  chatEl.appendChild(el);
  scrollEl.scrollTop=scrollEl.scrollHeight;
}

function addAssistantTurn(){
  const wrap=document.createElement('div');
  wrap.className='turn-asst';
  const body=document.createElement('div');
  body.className='asst-body';
  const meta=document.createElement('div');
  meta.className='meta';
  wrap.append(body,meta);
  chatEl.appendChild(wrap);
  scrollEl.scrollTop=scrollEl.scrollHeight;
  return {body,meta};
}

function setBusy(busy){
  sendBtn.textContent=busy?'Stop':'Send';
  sendBtn.className=busy?'btn btn-stop':'btn btn-send';
  setDots(busy?'live':(serverOk?'ok':'err'));
}

async function pollHealth(){
  try{
    const r=await fetch('/health');
    if(!r.ok)throw new Error('HTTP '+r.status);
    const d=await r.json();
    serverOk=true;
    if(!ctrl)setDots('ok');
    modelId=d.model||modelId;
    $('modelName').textContent=modelId||'navisalt';
    $('statRss').textContent=((d.vm_rss_kb||0)/1024).toFixed(0)+' MiB';
    const swap=d.vm_swap_kb||0,evict=d.amd_evicted_vram_kib||0;
    const swEl=$('statSwap'),evEl=$('statEvict');
    swEl.textContent=swap+' kB';swEl.className='stat-v '+(swap===0?'ok':'warn');
    evEl.textContent=evict+' KiB';evEl.className='stat-v '+(evict===0?'ok':'warn');
    if(typeof d.top_p==='number')$('statTopP').textContent=d.top_p.toFixed(2);
    if(typeof d.top_k==='number')$('statTopK').textContent=String(d.top_k);
    if(typeof d.max_seq==='number'&&d.max_seq>0){
      serverMaxSeq=d.max_seq;
      $('statMaxSeq').textContent=String(d.max_seq);
      $('maxTok').max=String(d.max_seq);
    }
    if(!cfgInit){
      if(typeof d.default_temp==='number')$('temp').value=d.default_temp.toFixed(2);
      if(typeof d.max_tokens==='number'&&d.max_tokens>0)$('maxTok').value=String(d.max_tokens);
      if(typeof d.no_think==='boolean')$('effort').value=d.no_think?'off':'medium';
      cfgInit=true;
    }
  }catch(_){
    serverOk=false;
    if(!ctrl)setDots('err');
    $('modelName').textContent='Server unreachable. Check navisalt serve.';
  }
}

async function send(){
  if(ctrl){ctrl.abort();return;}
  const text=inputEl.value.trim();
  if(!text)return;
  inputEl.value='';autoSize();setRail(false);
  const sess=currentSession();
  if(!messages.length)sess.title=text.slice(0,48);
  sess.updatedAt=Date.now();
  messages.push({role:'user',content:text});
  saveSessions();renderSessionList();
  addUserTurn(text);
  const ui=addAssistantTurn();
  renderAssistant(ui.body,'');
  const payloadMsgs=[];
  const sys=$('sysPrompt').value.trim();
  if(sys)payloadMsgs.push({role:'system',content:sys});
  payloadMsgs.push(...messages.map(m=>({role:m.role,content:m.content})));
  const useStream=$('stream').checked;
  const headers={'Content-Type':'application/json'};
  const key=$('apiKey').value.trim();
  if(key)headers['Authorization']='Bearer '+key;
  const rawTemp=parseFloat($('temp').value);
  let maxTok=parseInt($('maxTok').value,10)||(serverMaxSeq>0?Math.min(serverMaxSeq,2048):2048);
  if(maxTok<1)maxTok=1;
  if(serverMaxSeq>0&&maxTok>serverMaxSeq)maxTok=serverMaxSeq;
  $('maxTok').value=String(maxTok);
  const effort=$('effort').value;
  const expectThink=effort!=='off';
  const body={
    model:modelId||'navisalt-qwen4-35b-a3b',
    messages:payloadMsgs,
    temperature:Number.isFinite(rawTemp)?rawTemp:0,
    max_tokens:maxTok,
    reasoning_effort:effort,
    stream:useStream
  };
  ctrl=new AbortController();
  setBusy(true);
  const t0=performance.now();
  let acc='',thinkAcc='',ansAcc='',tokens=0;
  const composeAcc=()=>thinkAcc?('<think>'+thinkAcc+(ansAcc?'</think>'+ansAcc:'')):ansAcc;
  try{
    const resp=await fetch('/v1/chat/completions',{method:'POST',headers,body:JSON.stringify(body),signal:ctrl.signal});
    if(!resp.ok){
      const msg=await resp.text();
      throw new Error(resp.status===401?'Unauthorized. Enter the matching API key in the left rail.':'Request failed (HTTP '+resp.status+'): '+msg);
    }
    if(useStream&&resp.body){
      const reader=resp.body.getReader(),dec=new TextDecoder();
      let buf='';
      for(;;){
        const{value,done}=await reader.read();
        if(done)break;
        buf+=dec.decode(value,{stream:true});
        const lines=buf.split('\n');buf=lines.pop();
        for(const line of lines){
          const s=line.trim();
          if(!s.startsWith('data:'))continue;
          const data=s.slice(5).trim();
          if(data==='[DONE]')continue;
          try{
            const j=JSON.parse(data);
            const d=j.choices&&j.choices[0]&&j.choices[0].delta;
            if(d){
              let changed=false;
              if(d.reasoning_content){thinkAcc+=d.reasoning_content;tokens++;changed=true;}
              if(d.content){ansAcc+=d.content;tokens++;changed=true;}
              if(changed){acc=composeAcc();renderAssistant(ui.body,acc,expectThink);scrollEl.scrollTop=scrollEl.scrollHeight;}
            }
            if(j.usage&&j.usage.completion_tokens)tokens=j.usage.completion_tokens;
          }catch(_){}
        }
      }
      if(thinkAcc&&!ansAcc)acc='<think>'+thinkAcc+'</think>';
    }else{
      const j=await resp.json();
      const msg=j.choices&&j.choices[0]&&j.choices[0].message;
      thinkAcc=(msg&&msg.reasoning_content)||'';
      ansAcc=(msg&&msg.content)||'';
      acc=thinkAcc?('<think>'+thinkAcc+'</think>'+ansAcc):ansAcc;
      tokens=(j.usage&&j.usage.completion_tokens)||Math.max(1,Math.round(acc.length/4));
      renderAssistant(ui.body,acc,expectThink);
    }
    const sec=Math.max(0.001,(performance.now()-t0)/1000);
    const metaTxt=(tokens/sec).toFixed(1)+' tok/s   '+tokens+' tokens   '+sec.toFixed(2)+' s';
    messages.push({role:'assistant',content:acc,meta:metaTxt,expectThink});
    currentSession().updatedAt=Date.now();
    saveSessions();
    ui.meta.textContent=metaTxt;
  }catch(e){
    if(e.name==='AbortError'){
      if(acc)messages.push({role:'assistant',content:acc,meta:'Stopped',expectThink});
      saveSessions();
      ui.meta.textContent='Stopped';
    }else{
      ui.body.innerHTML='<div class="err-box">'+esc(e.message)+'</div>';
      messages.pop();
      saveSessions();renderSessionList();
    }
  }finally{
    ctrl=null;setBusy(false);pollHealth();
  }
}

chatEl.addEventListener('click',e=>{
  const btn=e.target.closest('.copy-btn');
  if(!btn)return;
  const code=btn.closest('.code-wrap').querySelector('code');
  if(!code||!navigator.clipboard)return;
  navigator.clipboard.writeText(code.textContent).then(()=>{
    btn.textContent='Copied';
    setTimeout(()=>{btn.textContent='Copy';},1400);
  }).catch(()=>{});
});
$('openRail').onclick=()=>setRail(true);
$('closeRail').onclick=()=>setRail(false);
scrim.onclick=()=>setRail(false);
$('newBtn').onclick=newSession;
sendBtn.onclick=send;
inputEl.addEventListener('input',autoSize);
inputEl.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
loadSessions();
renderSessionList();
renderActiveChat();
pollHealth();
setInterval(pollHealth,5000);
</script>
</body>
</html>
)HTML";

} // namespace navisalt

#endif // NAVISALT_WEBUI_HTML_HPP
