#pragma once
// chat_ui.hpp — Permanent Safari-Proof MOLOCH v0.1 · AI-on-SoC Web UI (Powered by OROCHI Pure Vulkan 1.2)
// Features: CompilerActor Live Verification & Auto-Repair · Persistent Repo Brains (.orokv) · Zero-Leak Model Hot-Switch · Live TTFT & Speed HUD
namespace orochi {

extern const char OROCHI_CHAT_UI_HTML[] = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,viewport-fit=cover">
<title>MOLOCH v0.1 · AI-on-SoC</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;height:100dvh;overflow:hidden;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#090d12;color:#e6edf3}
body{display:flex;flex-direction:column}
header{padding:max(10px,env(safe-area-inset-top)) 12px 10px;border-bottom:1px solid #1e2a36;background:#0e151d;flex-shrink:0}
.top-row{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;flex-wrap:wrap}
.brand{font-weight:700;color:#58f2b8;font-size:13px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.sel-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px}
@media(max-width:540px){.sel-grid{grid-template-columns:1fr}.hud{grid-template-columns:repeat(2,1fr)}.pill{padding:4px 7px;font-size:10.5px}}
.msel{width:100%;background:#090d12;color:#e6edf3;border:1px solid #2a394a;border-radius:6px;padding:5px 8px;font:inherit;font-size:11px;cursor:pointer}
.msel:disabled{opacity:.5;cursor:wait}
.msel.brain-on{border-color:#58f2b8;color:#7dffcc}
.ctrl{display:flex;gap:5px;flex-shrink:0;flex-wrap:wrap}
.pill{background:#18222e;color:#9fb0c4;border:1px solid #2a394a;border-radius:6px;padding:4px 8px;font:inherit;font-size:11px;cursor:pointer;white-space:nowrap}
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
.msg{padding:10px 12px;border-radius:10px;line-height:1.45;font-size:13px;max-width:100%;min-width:0}
.user{background:#162536;align-self:flex-end;max-width:88%;border:1px solid #28425e;white-space:pre-wrap;overflow-wrap:anywhere}
.assistant{background:#101821;align-self:flex-start;width:100%;border:1px solid #1d2b3a}
.think-box{margin-bottom:8px;border:1px solid #223040;border-radius:7px;background:#0b1118}
.think-box summary{padding:6px 10px;font-size:11px;color:#8ba0b8;cursor:pointer;user-select:none}
.think-body{padding:8px 10px;border-top:1px solid #1c2734;font-size:11.5px;color:#8ea1b5;white-space:pre-wrap;overflow-wrap:anywhere;max-height:240px;overflow-y:auto}
.ans-body{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
.moloch-box{margin-top:8px;border-radius:7px;font-size:11px;overflow:hidden;max-width:100%;border:1px solid #1d2b3a;background:#0b1118}
.moloch-badge{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:6px 9px;font-weight:700;flex-wrap:wrap;overflow-wrap:anywhere;word-break:break-word}
.moloch-badge.working{background:#102133;color:#79c0ff}
.moloch-badge.repair{background:#2b200d;color:#f5c26b}
.moloch-badge.pass{background:#0f291f;color:#58f2b8}
.moloch-badge.fail{background:#2d1418;color:#ff8e8e}
.moloch-box.working{border-color:#264d73}
.moloch-box.repair{border-color:#6b4e1b}
.moloch-box.pass{border-color:#236e50}
.moloch-box.fail{border-color:#752b34}
.moloch-meta{font-weight:400;font-size:10px;opacity:.88;white-space:nowrap}
.moloch-diag{border-top:1px solid rgba(255,255,255,.08);background:#090d12}
.moloch-diag summary{padding:5px 9px;font-size:10.5px;color:#9fb0c4;cursor:pointer;user-select:none}
.moloch-diag pre{margin:0;padding:7px 9px;font-family:inherit;font-size:10.5px;color:#c9d5e3;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;max-height:200px;overflow-y:auto;border-top:1px solid #1a2430}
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
    <div class="brand" id="mname">MOLOCH v0.1 · AI-on-SoC</div>
    <div class="ctrl">
      <button class="pill on" id="vrf" type="button">Verify: ON</button>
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
    <div class="stat"><div class="k">Prefill / TTFT</div><div class="v w" id="s_ttft">—</div></div>
    <div class="stat"><div class="k">VRAM</div><div class="v" id="s_vram">...</div></div>
    <div class="stat"><div class="k">Engine</div><div class="v w" id="s_st">IDLE</div></div>
  </div>
</header>
<div id="chat"></div>
<form class="bar" id="f">
  <textarea id="inp" rows="1" placeholder="Ask MOLOCH..."></textarea>
  <button class="send" id="btn" type="submit">Send</button>
  <button class="stop" id="stp" type="button">Stop</button>
</form>
<script>
const chat=document.getElementById('chat'),inp=document.getElementById('inp'),btn=document.getElementById('btn'),stp=document.getElementById('stp'),vrfBtn=document.getElementById('vrf'),thkBtn=document.getElementById('thk'),msel=document.getElementById('msel'),bsel=document.getElementById('bsel');
const sTps=document.getElementById('s_tps'),sTtft=document.getElementById('s_ttft'),sVram=document.getElementById('s_vram'),sSt=document.getElementById('s_st'),mname=document.getElementById('mname');
const bstrip=document.getElementById('bstrip'),binfo=document.getElementById('binfo'),bfiles=document.getElementById('bfiles'),bfilesBtn=document.getElementById('bfiles_btn');
let hist=[],thinkOn=(localStorage.getItem('orochi_think')!=='0'),verifyOn=(localStorage.getItem('moloch_verify')!=='0'),activeJob=0,pollTimer=null,activeBox=null,curModel='',curBrain='';

function syncThinkBtn(){thkBtn.textContent=thinkOn?'Think: ON':'Think: OFF';thkBtn.classList.toggle('on',thinkOn);}
function syncVerifyBtn(){vrfBtn.textContent=verifyOn?'Verify: ON':'Verify: OFF';vrfBtn.classList.toggle('on',verifyOn);}
syncThinkBtn();
syncVerifyBtn();
thkBtn.onclick=()=>{thinkOn=!thinkOn;localStorage.setItem('orochi_think',thinkOn?'1':'0');syncThinkBtn();};
vrfBtn.onclick=()=>{verifyOn=!verifyOn;localStorage.setItem('moloch_verify',verifyOn?'1':'0');syncVerifyBtn();};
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

function stripThinkForHist(txt){
  if(!txt)return '';
  let s=String(txt).replace(/<think>[\s\S]*?<\/think>\s*/g,'');
  const bare=s.lastIndexOf('</think>');
  if(bare>=0) s=s.slice(bare+8);
  const open=s.indexOf('<think>');
  if(open>=0) s=s.slice(0,open);
  return s.trim();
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
  const pipeEl=window.OrochiOuroUI?window.OrochiOuroUI.createPipelineEl():null;
  const det=document.createElement('details');det.className='think-box';det.style.display='none';
  const sum=document.createElement('summary');sum.textContent='Reasoning...';
  const tbody=document.createElement('div');tbody.className='think-body';
  det.appendChild(sum);det.appendChild(tbody);
  const ans=document.createElement('div');ans.className='ans-body';
  const mbox=document.createElement('div');mbox.className='moloch-box';mbox.style.display='none';
  const foot=document.createElement('div');foot.className='mfoot';
  const ftxt=document.createElement('span');ftxt.textContent='Starting on GPU...';
  const codeBtn=document.createElement('button');codeBtn.type='button';codeBtn.className='copy-btn';codeBtn.textContent='Copy Code';codeBtn.style.display='none';
  const cbtn=document.createElement('button');cbtn.type='button';cbtn.className='copy-btn';cbtn.textContent='Copy';
  const rbtn=document.createElement('button');rbtn.type='button';rbtn.className='copy-btn';rbtn.textContent='Copy Think';rbtn.style.display='none';
  const box={el,pipeEl,det,sum,tbody,ans,mbox,ftxt,codeBtn,cbtn,rbtn,cleanText:'',thinkText:'',codeText:'',molochKey:''};
  codeBtn.onclick=()=>copyText(box.codeText,codeBtn,'Copy Code');
  cbtn.onclick=()=>copyText(box.cleanText||ans.textContent||tbody.textContent,cbtn,'Copy');
  rbtn.onclick=()=>copyText(box.thinkText||tbody.textContent,rbtn,'Copy Think');
  const bgrp=document.createElement('span');bgrp.style.display='flex';bgrp.style.gap='6px';bgrp.style.flexWrap='wrap';
  bgrp.appendChild(rbtn);bgrp.appendChild(codeBtn);bgrp.appendChild(cbtn);
  foot.appendChild(ftxt);foot.appendChild(bgrp);
  if(pipeEl) el.appendChild(pipeEl);
  el.appendChild(det);el.appendChild(ans);el.appendChild(mbox);el.appendChild(foot);
  chat.appendChild(el);chat.scrollTop=chat.scrollHeight;
  return box;
}

function renderMolochBadge(j,box){
  const ph=j.phase||'';
  const m=j.moloch||null;
  let key=ph;
  if(ph==='review') key+=`|${j.pf_done||0}|${j.pf_total||0}|${Math.round(j.sec||0)}`;
  if(m&&m.has_code) key+=`|${m.verified}|${m.repaired}|${m.compile_exit}|${m.run_exit}|${(m.diagnostics||'').length}`;
  if(box.molochKey===key) return;
  box.molochKey=key;
  const mbox=box.mbox;
  mbox.innerHTML='';
  if(ph==='verify'){
    mbox.className='moloch-box working';
    mbox.style.display='block';
    const b=document.createElement('div');b.className='moloch-badge working';
    const l=document.createElement('span');l.textContent='CompilerActor: compiling & running tests...';
    const r=document.createElement('span');r.className='moloch-meta';r.textContent='MOLOCH';
    b.appendChild(l);b.appendChild(r);mbox.appendChild(b);
    return;
  }
  if(ph==='review'){
    mbox.className='moloch-box working';
    mbox.style.display='block';
    const b=document.createElement('div');b.className='moloch-badge working';
    const prog=(j.pf_total>0)?` (${(j.pf_done||0).toLocaleString()}/${j.pf_total.toLocaleString()} tok · ${Math.round(j.sec||0)}s)`:` (${Math.round(j.sec||0)}s)`;
    const l=document.createElement('span');l.textContent='BigBrain (763B Teacher): reviewing Student code'+prog;
    const r=document.createElement('span');r.className='moloch-meta';r.textContent='TinyBrain -> Compiler -> BigBrain';
    b.appendChild(l);b.appendChild(r);mbox.appendChild(b);
    return;
  }
  if(ph==='repair'){
    mbox.className='moloch-box repair';
    mbox.style.display='block';
    const b=document.createElement('div');b.className='moloch-badge repair';
    const l=document.createElement('span');l.textContent='TinyBrain (Student): rectifying with Teacher & Compiler feedback...';
    const r=document.createElement('span');r.className='moloch-meta';r.textContent='BigBrain -> TinyBrain -> Compiler';
    b.appendChild(l);b.appendChild(r);mbox.appendChild(b);
    return;
  }
  if(m&&m.has_code){
    const comp=m.compiler||'compiler';
    const files=Array.isArray(m.files)?m.files:[];
    const actors=Array.isArray(m.actors)?m.actors:[];
    const ok=!!m.verified;
    mbox.className='moloch-box '+(ok?'pass':'fail');
    mbox.style.display='block';
    const b=document.createElement('div');b.className='moloch-badge '+(ok?'pass':'fail');
    const l=document.createElement('span');
    if(ok){
      const runPart=(m.run_exit===0)?' · RUN PASS':'';
      l.textContent=m.repaired?`REPAIRED & VERIFIED · ${comp} PASS${runPart}`:`MOLOCH VERIFIED · ${comp} PASS${runPart}`;
    }else if(m.compile_exit===0&&m.run_exit>0){
      l.textContent=`RUNTIME FAILED (exit ${m.run_exit})`;
    }else{
      l.textContent=`COMPILE FAILED (exit ${m.compile_exit})`;
    }
    const metaParts=[];
    if(typeof m.student_tps==='number'&&m.student_tps>0) metaParts.push(`Student ${m.student_tps.toFixed(0)} t/s`);
    if(files.length) metaParts.push(`${files.length} file${files.length===1?'':'s'}`);
    if(typeof m.elapsed_ms==='number'&&m.elapsed_ms>0) metaParts.push(`${Math.round(m.elapsed_ms)}ms`);
    const r=document.createElement('span');r.className='moloch-meta';r.textContent=metaParts.join(' · ');
    b.appendChild(l);b.appendChild(r);mbox.appendChild(b);

    const lines=[];
    if(files.length) lines.push('Files: '+files.join(', '));
    if(m.teacher_review&&m.teacher_review.trim()) lines.push('\nBigBrain (763B Teacher) Review:\n'+m.teacher_review.trim());
    if(m.diagnostics&&m.diagnostics.trim()) lines.push('\nCompilerActor Diagnostics:\n'+m.diagnostics.trim());
    if(actors.length){
      lines.push('\nActorFabric Trace:');
      for(const a of actors){
        const ms=typeof a.ms==='number'?`${a.ms.toFixed(1)}ms`:'';
        lines.push(`- ${a.actor}: ${a.action}${a.detail?' ('+a.detail+')':''}${ms?' · '+ms:''}`);
      }
    }
    if(lines.length){
      const det=document.createElement('details');det.className='moloch-diag';
      const sum=document.createElement('summary');
      sum.textContent=ok?'Compiler & ActorFabric details (tap to expand)':'Compiler diagnostics (tap to expand)';
      const pre=document.createElement('pre');pre.textContent=lines.join('\n');
      det.appendChild(sum);det.appendChild(pre);mbox.appendChild(det);
    }
    return;
  }
  mbox.style.display='none';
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
    inp.placeholder=`Ask ${curModel||'MOLOCH'}...`;
  }
}

function renderJob(j,box){
  if(j.vram_gib) sVram.textContent=j.vram_gib.toFixed(2)+' GiB';
  if(window.OrochiOuroUI&&box.pipeEl&&j.ouro_pipeline){
    window.OrochiOuroUI.updatePipeline(box.pipeEl,j.ouro_pipeline);
  }
  const pfMs=j.pf_ms||0;
  const pfSec=(pfMs/1000).toFixed(1)+'s';
  const pfStr=pfMs>=1000?pfSec:Math.round(pfMs)+'ms';
  const pfTps=j.pf_tps>0?j.pf_tps:(j.pf_total>0&&pfMs>1?j.pf_total/(pfMs/1000):0);
  if(j.phase==='prefill'&&!j.ouro_pipeline){
    sTtft.textContent=j.pf_total>0?`${pfSec} · ${(j.pf_done||0).toLocaleString()}/${j.pf_total.toLocaleString()}`:pfSec;
    sTps.textContent=j.pf_tps>0?`${Math.round(j.pf_tps)} t/s`:'prefill';
    sSt.textContent=j.pf_total>0?`PF ${Math.round(100*(j.pf_done||0)/j.pf_total)}%`:'PREFILL';
    const spd=j.pf_tps>0?` · ${j.pf_tps.toFixed(1)} t/s`:'';
    const prog=j.pf_total>0?`${(j.pf_done||0).toLocaleString()}/${j.pf_total.toLocaleString()} tok · `:'';
    box.ftxt.textContent=`Prefilling: ${prog}${pfSec}${spd}${j.pf_cached>0?` (${j.pf_cached.toLocaleString()} cached)`:''}...`;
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
  if(!j.ouro_pipeline) renderMolochBadge(j,box);
  if(j.tps) sTps.textContent=j.tps.toFixed(1)+' t/s';
  if(pfMs>0){
    sTtft.textContent=j.pf_cached>0?`${pfStr} · ${(j.pf_cached/1000).toFixed(1)}K hit`:(pfTps>0?`${pfStr} · ${Math.round(pfTps)} t/s`:pfStr);
  }
  const stMap={verify:'VERIFY',review:'REVIEW',repair:'RECTIFY',ling_blueprint:'LING BLUEPRINT',ttt_train:'GPU TTT',ouro_gen:'OURO LOOP',wipe:'WIPE 0B'};
  if(stMap[j.phase]){
    sSt.textContent=stMap[j.phase];
  }else{
    sSt.textContent=done?j.phase.toUpperCase():(sp.inThink?'THINK':'STREAM');
  }
  const pfFoot=pfMs>0?(j.pf_cached>0?` · PF ${pfStr} (${j.pf_cached.toLocaleString()} hit)`:` · PF ${pfStr}`):'';
  const statusLabel=stMap[j.phase]||(done?j.phase.toUpperCase():'LIVE');
  box.ftxt.textContent=`${statusLabel}: ${(j.tps||0).toFixed(1)} t/s · ${(j.tok||0).toLocaleString()} tok${pfFoot} · ${(j.vram_gib||0).toFixed(2)} GiB`;
  chat.scrollTop=chat.scrollHeight;
}

async function pollOnce(){
  if(!activeJob||!activeBox)return;
  let delay=100;
  try{
    const r=await fetch('/api/poll?id='+activeJob,{cache:'no-store'});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const j=await r.json();
    renderJob(j,activeBox);
    if(j.phase==='prefill'||j.phase==='verify') delay=200;
    if(j.phase==='done'||j.phase==='stopped'||j.phase==='idle'){
      const finished=(j.phase==='done')?stripThinkForHist(activeBox.cleanText):'';
      if(finished){
        hist.push({role:'assistant',content:finished});
      }else if(hist.length&&hist[hist.length-1].role==='user'){
        hist.pop();
      }
      activeJob=0;activeBox=null;localStorage.removeItem('orochi_job');setRunning(false);
      if(pollTimer){clearTimeout(pollTimer);pollTimer=null;}
      return;
    }
  }catch(_){}
  pollTimer=setTimeout(pollOnce,delay);
}

document.addEventListener('visibilitychange',()=>{if(!document.hidden&&activeJob){if(pollTimer)clearTimeout(pollTimer);pollOnce();}});

document.getElementById('clr').onclick=async()=>{
  if(activeJob)await fetch('/api/stop',{method:'POST'}).catch(()=>{});
  activeJob=0;activeBox=null;localStorage.removeItem('orochi_job');
  if(pollTimer){clearTimeout(pollTimer);pollTimer=null;}
  hist=[];chat.innerHTML='';sTps.textContent='ready';if(!curBrain)sTtft.textContent='—';sSt.textContent='FLUSH';setRunning(false);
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
  activeBox=makeAssistantBox();setRunning(true);sSt.textContent='PREFILL';sTps.textContent='prefill';sTtft.textContent='0.0s';
  try{
    const cleanHist=hist.map(m=>m.role==='assistant'?{role:'assistant',content:stripThinkForHist(m.content)}:m).filter(m=>m.content&&m.content.trim().length>0);
    const ouroOpts=window.OrochiOuroUI?window.OrochiOuroUI.getRequestOptions():{};
    const r=await fetch('/api/start',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(Object.assign({messages:cleanHist,max_tokens:16384,temperature:0.2,think:thinkOn,verify:verifyOn},ouroOpts))});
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
  if(window.OrochiOuroUI) window.OrochiOuroUI.initControls();
  curModel=d.model||'';
  mname.textContent=d.ouro_ling?`OROCHI · Ouro-2.6B + Ling-3.0-Flash · Ephemeral GPU TTT`:(d.moloch?`MOLOCH v${d.moloch} · AI-on-SoC`:`OROCHI v${d.version||'0.3.0'} · Vulkan 1.2`);
  inp.placeholder=d.ouro_ling?'Paste any coding task (single or multi-file)...':`Ask ${d.model||'MOLOCH'}...`;
  sVram.textContent=`${d.vram_gib.toFixed(2)} GiB`;
  sSt.textContent=d.ouro_ling?'OURO+LING':(d.brain?'BRAIN READY':(d.dp4a?`DP4A B=${d.prefill_b||64}`:'READY'));
  refreshModels();
  refreshBrains();
  const saved=Number(localStorage.getItem('orochi_job')||0);
  if(saved>0){
    fetch('/api/poll?id='+saved,{cache:'no-store'}).then(r=>r.json()).then(j=>{
      const busyPh=['prefill','stream','verify','repair','ling_blueprint','ttt_train','ouro_gen','wipe'];
      if(j.job_id===saved&&(j.text||j.ouro_pipeline||busyPh.includes(j.phase))){
        activeBox=makeAssistantBox();renderJob(j,activeBox);
        if(busyPh.includes(j.phase)){activeJob=saved;setRunning(true);pollOnce();}
      }
    }).catch(()=>{});
  }
}).catch(()=>{});
</script></body></html>)HTML";

} // namespace orochi
