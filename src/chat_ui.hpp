#pragma once
// chat_ui.hpp — Permanent Safari-Proof OROCHI Web UI (Background Job Polling · Live HUD · Collapsible <think> · 1-Tap Copy)
// Survives iOS Safari app switching, screen lock, and page reload cleanly!
namespace orochi {

static const char* OROCHI_CHAT_UI_HTML = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>OROCHI Live — Pure Vulkan 1.2</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100dvh;overflow:hidden;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#090d12;color:#e6edf3}
body{display:flex;flex-direction:column}
header{padding:max(10px,env(safe-area-inset-top)) 12px 10px;border-bottom:1px solid #1e2a36;background:#0e151d;flex-shrink:0}
.top-row{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}
.brand{font-weight:700;color:#58f2b8;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ctrl{display:flex;gap:6px;flex-shrink:0}
.pill{background:#18222e;color:#9fb0c4;border:1px solid #2a394a;border-radius:6px;padding:4px 8px;font:inherit;font-size:11px;cursor:pointer}
.pill.on{background:#133529;color:#58f2b8;border-color:#58f2b8}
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
.mfoot{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:11px;color:#58f2b8;margin-top:8px;border-top:1px solid #1d2b3a;padding-top:6px}
.copy-btn{background:#182635;color:#58f2b8;border:1px solid #2b4760;border-radius:6px;padding:5px 12px;font:inherit;font-size:11px;font-weight:700;cursor:pointer;flex-shrink:0}
.copy-btn.ok{background:#183a2c;color:#7dffcc;border-color:#58f2b8}
.bar{display:flex;gap:8px;padding:10px 12px max(10px,env(safe-area-inset-bottom));border-top:1px solid #1e2a36;background:#0e151d;width:100%;max-width:860px;margin:0 auto;flex-shrink:0}
textarea{flex:1;min-width:0;background:#090d12;color:#e6edf3;border:1px solid #2a394a;border-radius:8px;padding:9px 10px;font:inherit;font-size:14px;resize:none;height:42px;max-height:120px}
button.send{background:#58f2b8;color:#081014;border:0;border-radius:8px;padding:0 14px;font-weight:700;font:inherit;font-size:13px;cursor:pointer;flex-shrink:0}
button.stop{background:#e05252;color:#fff;border:0;border-radius:8px;padding:0 12px;font-weight:700;font:inherit;font-size:13px;cursor:pointer;flex-shrink:0;display:none}
</style></head><body>
<header>
  <div class="top-row">
    <div class="brand" id="mname">OROCHI · Pure Vulkan 1.2 (0% CUDA)</div>
    <div class="ctrl">
      <button class="pill on" id="thk" type="button">Think: ON</button>
      <button class="pill" id="clr" type="button">Reset</button>
    </div>
  </div>
  <div class="hud">
    <div class="stat"><div class="k">Live Speed</div><div class="v" id="s_tps">ready</div></div>
    <div class="stat"><div class="k">Tokens</div><div class="v w" id="s_tok">0</div></div>
    <div class="stat"><div class="k">VRAM</div><div class="v" id="s_vram">...</div></div>
    <div class="stat"><div class="k">Status</div><div class="v w" id="s_st">IDLE</div></div>
  </div>
</header>
<div id="chat"></div>
<form class="bar" id="f">
  <textarea id="inp" rows="1" placeholder="Ask OROCHI..."></textarea>
  <button class="send" id="btn" type="submit">Send</button>
  <button class="stop" id="stp" type="button">Stop</button>
</form>
<script>
const chat=document.getElementById('chat'),inp=document.getElementById('inp'),btn=document.getElementById('btn'),stp=document.getElementById('stp'),thkBtn=document.getElementById('thk');
const sTps=document.getElementById('s_tps'),sTok=document.getElementById('s_tok'),sVram=document.getElementById('s_vram'),sSt=document.getElementById('s_st'),mname=document.getElementById('mname');
let hist=[],thinkOn=(localStorage.getItem('orochi_think')==='1'),activeJob=0,pollTimer=null,activeBox=null;

function syncThinkBtn(){thkBtn.textContent=thinkOn?'Think: ON':'Think: OFF';thkBtn.classList.toggle('on',thinkOn);}
syncThinkBtn();
thkBtn.onclick=()=>{thinkOn=!thinkOn;localStorage.setItem('orochi_think',thinkOn?'1':'0');syncThinkBtn();};

function copyText(txt,b){
  const done=()=>{b.textContent='Copied ✓';b.classList.add('ok');setTimeout(()=>{b.textContent='Copy';b.classList.remove('ok');},1600);};
  if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(txt).then(done).catch(()=>fallbackCopy(txt,done));}
  else fallbackCopy(txt,done);
}
function fallbackCopy(txt,done){
  const ta=document.createElement('textarea');ta.value=txt;ta.style.position='fixed';ta.style.left='-9999px';
  document.body.appendChild(ta);ta.focus();ta.select();try{document.execCommand('copy');done();}catch(_){}document.body.removeChild(ta);
}

function splitThink(raw){
  // Supports both <think>...</think> (Qwen) and <|channel>thought\n...<channel|> (Gemma 4)
  for(const endTag of ['</think>','<channel|>']){
    const idx=raw.indexOf(endTag);
    if(idx>=0){
      const t=raw.slice(0,idx).replace(/^(<think>|<\|channel>thought)\s*/,'').trim();
      const a=raw.slice(idx+endTag.length).replace(/^\s+/,'');
      return {think:t,ans:a,inThink:false};
    }
  }
  if(thinkOn||raw.startsWith('<think>')||raw.startsWith('<|channel>thought')){
    return {think:raw.replace(/^(<think>|<\|channel>thought)\s*/,''),ans:'',inThink:true};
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
  const cbtn=document.createElement('button');cbtn.type='button';cbtn.className='copy-btn';cbtn.textContent='Copy';
  const rbtn=document.createElement('button');rbtn.type='button';rbtn.className='copy-btn';rbtn.textContent='Copy Think';rbtn.style.display='none';
  const box={el,det,sum,tbody,ans,ftxt,cbtn,rbtn,cleanText:'',thinkText:''};
  cbtn.onclick=()=>copyText(box.cleanText||ans.textContent||tbody.textContent,cbtn);
  rbtn.onclick=()=>copyText(box.thinkText||tbody.textContent,rbtn);
  const bgrp=document.createElement('span');bgrp.style.display='flex';bgrp.style.gap='6px';
  bgrp.appendChild(rbtn);bgrp.appendChild(cbtn);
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
}

function renderJob(j,box){
  if(j.vram_gib) sVram.textContent=j.vram_gib.toFixed(2)+' GiB';
  if(j.phase==='prefill'){
    sSt.textContent=`PF ${j.pf_done}/${j.pf_total}`;
    sTps.textContent='prefill';
    box.ftxt.textContent=`Prefilling prompt: ${j.pf_done} / ${j.pf_total} tokens...`;
    return;
  }
  const sp=splitThink(j.text||'');
  if(sp.think){
    box.det.style.display='block';
    box.rbtn.style.display='inline-block';
    box.thinkText=sp.think;
    box.sum.textContent=sp.inThink?`Thinking... (${sp.think.length} chars · tap to view)`:`Thought (${sp.think.length} chars · tap to expand)`;
    box.tbody.textContent=sp.think;
  }
  box.ans.textContent=sp.ans||(sp.inThink?'(Reasoning in progress — final code appears here...)':'');
  box.cleanText=sp.ans||j.text||'';
  if(j.tps) sTps.textContent=j.tps.toFixed(1)+' t/s';
  sTok.textContent=String(j.tok||0);
  const done=(j.phase==='done'||j.phase==='stopped');
  sSt.textContent=done?j.phase.toUpperCase():(sp.inThink?'THINK':'STREAM');
  box.ftxt.textContent=`${done?j.phase.toUpperCase():'LIVE'}: ${(j.tps||0).toFixed(1)} t/s · ${j.tok||0} tok · ${(j.sec||0).toFixed(1)}s · ${(j.vram_gib||0).toFixed(2)} GiB`;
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
  }catch(_){/* Safari resume / transient network blip — keep polling! */}
  pollTimer=setTimeout(pollOnce,100);
}

// Automatically resume immediately when switching back to iOS Safari!
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&activeJob){if(pollTimer)clearTimeout(pollTimer);pollOnce();}});

document.getElementById('clr').onclick=async()=>{
  if(activeJob)await fetch('/api/stop',{method:'POST'}).catch(()=>{});
  activeJob=0;activeBox=null;localStorage.removeItem('orochi_job');
  if(pollTimer){clearTimeout(pollTimer);pollTimer=null;}
  hist=[];chat.innerHTML='';sTps.textContent='ready';sTok.textContent='0';sSt.textContent='IDLE';setRunning(false);
};
stp.onclick=async()=>{await fetch('/api/stop',{method:'POST'}).catch(()=>{});};

inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();document.getElementById('f').requestSubmit();}});
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();const q=inp.value.trim();if(!q||activeJob)return;
  inp.value='';addUserMsg(q);hist.push({role:'user',content:q});
  activeBox=makeAssistantBox();setRunning(true);sSt.textContent='START';sTok.textContent='0';
  try{
    const r=await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:hist,max_tokens:32768,temperature:0.15,think:thinkOn})});
    const d=await r.json();
    activeJob=d.job_id;
    localStorage.setItem('orochi_job',String(activeJob));
    pollOnce();
  }catch(err){
    activeBox.ftxt.textContent='Start error: '+err;setRunning(false);activeBox=null;
  }
});

// On page load / Safari refresh: check GPU health + reconnect to any running/finished job!
fetch('/health').then(r=>r.json()).then(d=>{
  mname.textContent=`OROCHI · ${d.model} · ${d.quant||'4-bit S4'} · 0% CUDA`;
  inp.placeholder=`Ask ${d.model}...`;
  sVram.textContent=`${d.vram_gib.toFixed(2)} GiB`;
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
