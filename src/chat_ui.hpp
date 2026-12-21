#pragma once
// chat_ui.hpp — Permanent Safari-Proof OROCHI v0.3.0 Web UI
// Features: Persistent Repo Brains (.orokv) Switcher & Packed File Manifest · Zero-Leak Model Hot-Switch · Live TTFT & Speed HUD
namespace orochi {

static const char* OROCHI_CHAT_UI_HTML = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>OROCHI v0.3.0 — Persistent Repo Brains</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100dvh;overflow:hidden;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#090d12;color:#e6edf3}
body{display:flex;flex-direction:column}
header{padding:max(10px,env(safe-area-inset-top)) 12px 10px;border-bottom:1px solid #1e2a36;background:#0e151d;flex-shrink:0}
.top-row{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}
.brand{font-weight:700;color:#58f2b8;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sel-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px}
@media(max-width:540px){.sel-grid{grid-template-columns:1fr}}
.msel{width:100%;background:#090d12;color:#e6edf3;border:1px solid #2a394a;border-radius:6px;padding:5px 8px;font:inherit;font-size:11px;cursor:pointer}
.msel:disabled{opacity:.5;cursor:wait}
.msel.brain-on{border-color:#58f2b8;color:#7dffcc}
.ctrl{display:flex;gap:6px;flex-shrink:0}
.pill{background:#18222e;color:#9fb0c4;border:1px solid #2a394a;border-radius:6px;padding:4px 8px;font:inherit;font-size:11px;cursor:pointer}
.pill.on{background:#133529;color:#58f2b8;border-color:#58f2b8}
.brain-strip{display:none;margin-bottom:6px;background:#0b1915;border:1px solid #1e4d3d;border-radius:6px;padding:6px 8px;font-size:11px;color:#7dffcc}
.brain-strip.show{display:block}
.brain-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.brain-files{margin-top:6px;border-top:1px solid #1a3d31;padding-top:6px;max-height:160px;overflow-y:auto;display:none;font-size:10.5px;color:#a8c8bc}
.brain-files.open{display:block}
.bf-row{display:flex;justify-content:space-between;gap:8px;padding:2px 0;border-bottom:1px dashed #142c24}
.bf-row:last-child{border-bottom:0}
.bf-path{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer;color:#b8e6d5}
.bf-path:hover{color:#58f2b8;text-decoration:underline}
.bf-tok{color:#6d9c8c;flex-shrink:0}
.hud{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.stat{background:#090d12;border:1px solid #1e2a36;border-radius:6px;padding:5px 6px;min-width:0}
.stat .k{font-size:9px;color:#7c8fa6;text-transform:uppercase;letter-spacing:.4px}
.stat .v{font-size:12px;font-weight:700;color:#58f2b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat .v.w{color:#e6edf3}
#chat{flex:1;overflow-y:auto;overflow-x:hidden;padding:12px;display:flex;flex-direction:column;gap:10px;width:100%;max-width:860px;margin:0 auto}
.msg{padding:10px 12px;border-radius:10px;line-height:1.45;font-size:13px;max-width:100%}
.user{background:#162536;align-self:flex-end;max-width:88%;border:1px solid #28425e;white-space:pre-wrap;overflow-wrap:anywhere}
.assistant{background:#101821;align-self:flex-start;width:100%;border:1px solid #1d2b3a}
.think-box{margin-bottom:8px;border:1px solid #223040;border-radius:7px;background:#0b1118}
.think-box summary{padding:6px 10px;font-size:11px;color:#8ba0b8;cursor:pointer;user-select:none}
.think-body{padding:8px 10px;border-top:1px solid #1c2734;font-size:11.5px;color:#8ea1b5;white-space:pre-wrap;overflow-wrap:anywhere;max-height:240px;overflow-y:auto}
.ans-body{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
.mfoot{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:11px;color:#58f2b8;margin-top:8px;border-top:1px solid #1d2b3a;padding-top:6px;flex-wrap:wrap}
.copy-btn{background:#182635;color:#58f2b8;border:1px solid #2b4760;border-radius:6px;padding:5px 10px;font:inherit;font-size:11px;font-weight:700;cursor:pointer;flex-shrink:0}
.copy-btn.ok{background:#183a2c;color:#7dffcc;border-color:#58f2b8}
.bar{display:flex;gap:8px;padding:10px 12px max(10px,env(safe-area-inset-bottom));border-top:1px solid #1e2a36;background:#0e151d;width:100%;max-width:860px;margin:0 auto;flex-shrink:0}
textarea{flex:1;min-width:0;background:#090d12;color:#e6edf3;border:1px solid #2a394a;border-radius:8px;padding:9px 10px;font:inherit;font-size:14px;resize:none;height:42px;max-height:120px}
button.send{background:#58f2b8;color:#081014;border:0;border-radius:8px;padding:0 14px;font-weight:700;font:inherit;font-size:13px;cursor:pointer;flex-shrink:0}
button.stop{background:#e05252;color:#fff;border:0;border-radius:8px;padding:0 12px;font-weight:700;font:inherit;font-size:13px;cursor:pointer;flex-shrink:0;display:none}
</style></head><body>
<header>
  <div class="top-row">
    <div class="brand" id="mname">OROCHI v0.3.0</div>
    <div class="ctrl">
      <button class="pill" id="thk" type="button">Think: OFF</button>
      <button class="pill" id="clr" type="button">New Chat</button>
    </div>
  </div>
  <div class="sel-grid">
    <select class="msel" id="msel" title="Hot-Switch Model (0.00 GiB VRAM leak)"></select>
    <select class="msel" id="bsel" title="Mount Persistent Repo Brain (.orokv)"></select>
  </div>
  <div class="brain-strip" id="bstrip">
    <div class="brain-head">
      <span id="binfo"></span>
      <button class="pill on" id="bfiles_btn" type="button">Files</button>
    </div>
    <div class="brain-files" id="bfiles"></div>
  </div>
  <div class="hud">
    <div class="stat"><div class="k">Live Speed</div><div class="v" id="s_tps">ready</div></div>
    <div class="stat"><div class="k">TTFT / Cache</div><div class="v w" id="s_ttft">—</div></div>
    <div class="stat"><div class="k">VRAM</div><div class="v" id="s_vram">...</div></div>
    <div class="stat"><div class="k">Engine</div><div class="v w" id="s_st">IDLE</div></div>
  </div>
</header>
<div id="chat"></div>
<form class="bar" id="f">
  <textarea id="inp" rows="1" placeholder="Ask OROCHI..."></textarea>
  <button class="send" id="btn" type="submit">Send</button>
  <button class="stop" id="stp" type="button">Stop</button>
</form>
<script>
const chat=document.getElementById('chat'),inp=document.getElementById('inp'),btn=document.getElementById('btn'),stp=document.getElementById('stp'),thkBtn=document.getElementById('thk'),msel=document.getElementById('msel'),bsel=document.getElementById('bsel');
const sTps=document.getElementById('s_tps'),sTtft=document.getElementById('s_ttft'),sVram=document.getElementById('s_vram'),sSt=document.getElementById('s_st'),mname=document.getElementById('mname');
const bstrip=document.getElementById('bstrip'),binfo=document.getElementById('binfo'),bfiles=document.getElementById('bfiles'),bfilesBtn=document.getElementById('bfiles_btn');
let hist=[],thinkOn=(localStorage.getItem('orochi_think')==='1'),activeJob=0,pollTimer=null,activeBox=null,curModel='',curBrain='';

function syncThinkBtn(){thkBtn.textContent=thinkOn?'Think: ON':'Think: OFF';thkBtn.classList.toggle('on',thinkOn);}
syncThinkBtn();
thkBtn.onclick=()=>{thinkOn=!thinkOn;localStorage.setItem('orochi_think',thinkOn?'1':'0');syncThinkBtn();};
bfilesBtn.onclick=()=>{bfiles.classList.toggle('open');};

function copyText(txt,b,label){
  const done=()=>{b.textContent='Copied ✓';b.classList.add('ok');setTimeout(()=>{b.textContent=label;b.classList.remove('ok');},1600);};
  if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(txt).then(done).catch(()=>fallbackCopy(txt,done));}
  else fallbackCopy(txt,done);
}
function fallbackCopy(txt,done){
  const ta=document.createElement('textarea');ta.value=txt;ta.style.position='fixed';ta.style.left='-9999px';
  document.body.appendChild(ta);ta.focus();ta.select();try{document.execCommand('copy');done();}catch(_){}document.body.removeChild(ta);
}
function extractCodeBlocks(txt){
  const blocks=[]; const re=/```[a-zA-Z0-9_+-]*\n([\s\S]*?)```/g; let m;
  while((m=re.exec(txt))!==null) blocks.push(m[1].trimEnd());
  return blocks.join('\n\n');
}

function splitThink(raw){
  const museTags=[
    '<|eom|><|start|>assistant to=user<|message|>',
    '<|start|>assistant to=user<|message|>',
    '<|eom|><|start|>assistant to=commentary<|message|>',
    '<|eom|>',
    '</think>',
    '<channel|>'
  ];
  for(const endTag of museTags){
    const idx=raw.indexOf(endTag);
    if(idx>=0){
      const t=raw.slice(0,idx).replace(/^(<think>|<\|channel>thought|<\|start\|>assistant to=self<\|message\|>)\s*/,'').trim();
      const a=raw.slice(idx+endTag.length)
        .replace(/^(<\|start\|>assistant to=(user|commentary)<\|message\|>\s*)+/,'')
        .replace(/(<\|eom\|>|<\|eot\|>)+$/,'')
        .replace(/^\s+/,'');
      return {think:t,ans:a,inThink:false};
    }
  }
  if(thinkOn||raw.startsWith('<think>')||raw.startsWith('<|channel>thought')||raw.startsWith('<|start|>assistant to=self<|message|>')){
    return {think:raw.replace(/^(<think>|<\|channel>thought|<\|start\|>assistant to=self<\|message\|>)\s*/,''),ans:'',inThink:true};
  }
  return {think:'',ans:raw,inThink:false};
}

function makeAssistantBox(){
  const el=document.createElement('div');el.className='msg assistant';
  const det=document.createElement('details');det.className='think-box';det.style.display='none';
  const sum=document.createElement('summary');sum.textContent='Reasoning...';
  const tbody=document.createElement('div');tbody.className='think-body';
  det.appendChild(sum);det.appendChild(tbody);
  const ans=document.createElement('div');ans.className='ans-body';
  const foot=document.createElement('div');foot.className='mfoot';
  const ftxt=document.createElement('span');ftxt.textContent='Starting on GPU...';
  const codeBtn=document.createElement('button');codeBtn.type='button';codeBtn.className='copy-btn';codeBtn.textContent='Copy Code';codeBtn.style.display='none';
  const cbtn=document.createElement('button');cbtn.type='button';cbtn.className='copy-btn';cbtn.textContent='Copy';
  const rbtn=document.createElement('button');rbtn.type='button';rbtn.className='copy-btn';rbtn.textContent='Copy Think';rbtn.style.display='none';
  const box={el,det,sum,tbody,ans,ftxt,codeBtn,cbtn,rbtn,cleanText:'',thinkText:'',codeText:''};
  codeBtn.onclick=()=>copyText(box.codeText,codeBtn,'Copy Code');
  cbtn.onclick=()=>copyText(box.cleanText||ans.textContent||tbody.textContent,cbtn,'Copy');
  rbtn.onclick=()=>copyText(box.thinkText||tbody.textContent,rbtn,'Copy Think');
  const bgrp=document.createElement('span');bgrp.style.display='flex';bgrp.style.gap='6px';
  bgrp.appendChild(rbtn);bgrp.appendChild(codeBtn);bgrp.appendChild(cbtn);
  foot.appendChild(ftxt);foot.appendChild(bgrp);
  el.appendChild(det);el.appendChild(ans);el.appendChild(foot);
  chat.appendChild(el);chat.scrollTop=chat.scrollHeight;
  return box;
}

function addUserMsg(text){
  const el=document.createElement('div');el.className='msg user';el.textContent=text;
  chat.appendChild(el);chat.scrollTop=chat.scrollHeight;
}

function setRunning(on){
  btn.style.display=on?'none':'block';
  stp.style.display=on?'block':'none';
  msel.disabled=on;
  bsel.disabled=on;
}

function renderBrainStatus(d){
  curBrain=d.active||'';
  bsel.innerHTML='';
  const noneOpt=document.createElement('option');
  noneOpt.value='none';
  noneOpt.textContent='Brain: None (Raw Model)';
  if(!curBrain) noneOpt.selected=true;
  bsel.appendChild(noneOpt);
  for(const b of (d.brains||[])){
    const o=document.createElement('option');
    o.value=b.name;
    const mb=(b.size_bytes/1048576).toFixed(0)+' MB';
    const kt=(b.n_tokens/1000).toFixed(1)+'K tok';
    o.textContent=`Brain: ${b.name} (${kt} · ${mb})${b.compatible?'':' [other model]'}`;
    if(!b.compatible) o.disabled=true;
    if(b.name===curBrain) o.selected=true;
    bsel.appendChild(o);
  }
  bsel.classList.toggle('brain-on',!!curBrain);
  if(curBrain){
    const m=d.manifest||{};
    const files=m.files||[];
    const mb=(d.active_bytes/1048576).toFixed(1);
    binfo.textContent=`BRAIN: ${curBrain} · ${(d.active_tokens||0).toLocaleString()} tok · ${files.length} files · ${mb} MB · mounted in ${Number(d.mount_ms||0).toFixed(0)} ms`;
    bfilesBtn.textContent=`Files (${files.length})`;
    bfiles.innerHTML='';
    for(const f of files){
      const row=document.createElement('div');row.className='bf-row';
      const p=document.createElement('span');p.className='bf-path';p.textContent=f.path;
      p.title='Click to ask about this file';
      p.onclick=()=>{inp.value=`Explain what ${f.path} does and list its main functions/constants.`;inp.focus();bfiles.classList.remove('open');};
      const t=document.createElement('span');t.className='bf-tok';t.textContent=`${f.tok_count} tok`;
      row.appendChild(p);row.appendChild(t);bfiles.appendChild(row);
    }
    bstrip.classList.add('show');
    sTtft.textContent=`${(d.active_tokens/1000).toFixed(1)}K ready`;
    inp.placeholder=`Ask anything about ${m.name||curBrain}...`;
  }else{
    bstrip.classList.remove('show');
    bfiles.classList.remove('open');
    sTtft.textContent='—';
    inp.placeholder=`Ask ${curModel||'OROCHI'}...`;
  }
}

function renderJob(j,box){
  if(j.vram_gib) sVram.textContent=j.vram_gib.toFixed(2)+' GiB';
  if(j.phase==='prefill'){
    sSt.textContent=`PF ${j.pf_done}/${j.pf_total}`;
    sTps.textContent='prefill';
    box.ftxt.textContent=`Prefilling: ${j.pf_done} / ${j.pf_total} tok (cached ${j.pf_cached||0})...`;
    return;
  }
  const sp=splitThink(j.text||'');
  const done=(j.phase==='done'||j.phase==='stopped');
  if(sp.think){
    box.det.style.display='block';
    box.rbtn.style.display='inline-block';
    box.thinkText=sp.think;
    box.sum.textContent=(sp.inThink&&!done)?`Thinking... (${sp.think.length} chars · tap to view)`:`Thought (${sp.think.length} chars · tap to expand)`;
    box.tbody.textContent=sp.think;
  }
  box.ans.textContent=sp.ans||(sp.inThink?(done?'(Reasoning ended without a separate final block — tap Thought above.)':'(Reasoning in progress — final answer appears here...)'):'');
  box.cleanText=sp.ans||j.text||'';
  box.codeText=extractCodeBlocks(box.cleanText);
  box.codeBtn.style.display=box.codeText?'inline-block':'none';
  if(j.tps) sTps.textContent=j.tps.toFixed(1)+' t/s';
  if(j.pf_ms>0){
    const ttftStr=(j.pf_ms>=1000)?(j.pf_ms/1000).toFixed(2)+'s':Math.round(j.pf_ms)+'ms';
    sTtft.textContent=j.pf_cached>0?`${ttftStr} · ${(j.pf_cached/1000).toFixed(1)}K hit`:ttftStr;
  }
  sSt.textContent=done?j.phase.toUpperCase():(sp.inThink?'THINK':'STREAM');
  const cinfo=j.pf_cached>0?` · TTFT ${(j.pf_ms/1000).toFixed(2)}s (${j.pf_cached.toLocaleString()} cached)`:'';
  box.ftxt.textContent=`${done?j.phase.toUpperCase():'LIVE'}: ${(j.tps||0).toFixed(1)} t/s · ${j.tok||0} tok${cinfo} · ${(j.vram_gib||0).toFixed(2)} GiB`;
  chat.scrollTop=chat.scrollHeight;
}

async function pollOnce(){
  if(!activeJob||!activeBox)return;
  try{
    const r=await fetch('/api/poll?id='+activeJob,{cache:'no-store'});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const j=await r.json();
    renderJob(j,activeBox);
    if(j.phase==='done'||j.phase==='stopped'||j.phase==='idle'){
      const finished=activeBox.cleanText;
      if(finished)hist.push({role:'assistant',content:finished});
      activeJob=0;activeBox=null;localStorage.removeItem('orochi_job');setRunning(false);
      if(pollTimer){clearTimeout(pollTimer);pollTimer=null;}
      return;
    }
  }catch(_){}
  pollTimer=setTimeout(pollOnce,100);
}

document.addEventListener('visibilitychange',()=>{if(!document.hidden&&activeJob){if(pollTimer)clearTimeout(pollTimer);pollOnce();}});

document.getElementById('clr').onclick=async()=>{
  if(activeJob)await fetch('/api/stop',{method:'POST'}).catch(()=>{});
  activeJob=0;activeBox=null;localStorage.removeItem('orochi_job');
  if(pollTimer){clearTimeout(pollTimer);pollTimer=null;}
  hist=[];chat.innerHTML='';sTps.textContent='ready';sSt.textContent='FLUSH';setRunning(false);
  await fetch('/api/brain/reset',{method:'POST'}).catch(()=>{});
  sSt.textContent=curBrain?'BRAIN READY':'IDLE';
};
stp.onclick=async()=>{await fetch('/api/stop',{method:'POST'}).catch(()=>{});};

msel.onchange=async()=>{
  const target=msel.value;
  if(!target||target===curModel||activeJob)return;
  msel.disabled=true; bsel.disabled=true; sSt.textContent='SWITCH'; sTps.textContent='loading';
  try{
    const r=await fetch('/api/switch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:target})});
    const d=await r.json();
    if(!d.ok) throw new Error(d.error||'switch failed');
    curModel=d.model; hist=[]; chat.innerHTML='';
    sVram.textContent=`${d.vram_gib.toFixed(2)} GiB`;
    sTps.textContent='ready';
    sSt.textContent=d.dp4a?`DP4A B=${d.prefill_b}`:'READY';
    await refreshBrains();
  }catch(err){
    sSt.textContent='ERR'; msel.value=curModel;
    alert('Hot-switch failed: '+err);
  }finally{
    msel.disabled=false; bsel.disabled=false;
  }
};

bsel.onchange=async()=>{
  const target=bsel.value;
  if(activeJob)return;
  bsel.disabled=true; msel.disabled=true; sSt.textContent='MOUNT'; sTps.textContent='mounting';
  try{
    const r=await fetch('/api/brain/mount',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({brain:target})});
    const d=await r.json();
    if(!d.ok) throw new Error(d.error||'mount failed');
    hist=[]; chat.innerHTML='';
    renderBrainStatus(d.status);
    sTps.textContent='ready';
    sSt.textContent=curBrain?'BRAIN READY':'READY';
  }catch(err){
    sSt.textContent='ERR';
    alert('Brain mount failed: '+err);
    await refreshBrains();
  }finally{
    bsel.disabled=false; msel.disabled=false;
  }
};

inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}});
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();const q=inp.value.trim();if(!q||activeJob)return;
  inp.value='';addUserMsg(q);hist.push({role:'user',content:q});
  activeBox=makeAssistantBox();setRunning(true);sSt.textContent='START';
  try{
    const r=await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:hist,max_tokens:16384,temperature:0.6,think:thinkOn})});
    const d=await r.json();
    activeJob=d.job_id;
    localStorage.setItem('orochi_job',String(activeJob));
    pollOnce();
  }catch(err){
    activeBox.ftxt.textContent='Start error: '+err;setRunning(false);activeBox=null;
  }
});

async function refreshModels(){
  try{
    const r=await fetch('/api/models',{cache:'no-store'});
    const d=await r.json();
    curModel=d.active||'';
    msel.innerHTML='';
    for(const m of (d.models||[])){
      const o=document.createElement('option');
      o.value=m.name;
      const gb=m.size_bytes?(m.size_bytes/1073741824).toFixed(1)+' GB':'';
      o.textContent=gb?`${m.name} (${gb})`:m.name;
      if(m.name===curModel) o.selected=true;
      msel.appendChild(o);
    }
  }catch(_){}
}

async function refreshBrains(){
  try{
    const r=await fetch('/api/brains',{cache:'no-store'});
    const d=await r.json();
    renderBrainStatus(d);
  }catch(_){}
}

fetch('/health').then(r=>r.json()).then(d=>{
  curModel=d.model||'';
  mname.textContent=`OROCHI v${d.version||'0.3.0'} · Vulkan 1.2`;
  inp.placeholder=`Ask ${d.model}...`;
  sVram.textContent=`${d.vram_gib.toFixed(2)} GiB`;
  sSt.textContent=d.brain?'BRAIN READY':(d.dp4a?`DP4A B=${d.prefill_b||64}`:'READY');
  refreshModels();
  refreshBrains();
  const saved=Number(localStorage.getItem('orochi_job')||0);
  if(saved>0){
    fetch('/api/poll?id='+saved,{cache:'no-store'}).then(r=>r.json()).then(j=>{
      if(j.job_id===saved&&(j.text||j.phase==='prefill'||j.phase==='stream')){
        activeBox=makeAssistantBox();renderJob(j,activeBox);
        if(j.phase==='prefill'||j.phase==='stream'){activeJob=saved;setRunning(true);pollOnce();}
      }
    }).catch(()=>{});
  }
}).catch(()=>{});
</script></body></html>)HTML";

} // namespace orochi
