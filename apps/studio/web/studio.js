'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('video'), canvas = document.querySelector('canvas');
const fields = ['title','color','footer','zoom','position','enhance','style','start','strike','end'];
let projects=[], shots=[], picks=[], selected=new Set(), current, data, bestOnly=false;
let generation=0, manual=false, playback=false, busy=false, toastTimer, overlayTimer, overlayId=0;
function toast(text, timeout=4500){
  clearTimeout(toastTimer); $('toast').textContent=text; $('toast').hidden=!text;
  if(timeout) toastTimer=setTimeout(()=>$('toast').hidden=true,timeout);
}
async function api(url,body){
  const opts=body===undefined?{}:body instanceof FormData?{method:'POST',body}:
    {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};
  const res=await fetch(url,opts);
  if(!res.ok){
    const msg=await res.text();
    let detail; try{detail=JSON.parse(msg).detail;}catch{}
    throw Error(typeof detail==='string'?detail:msg.slice(0,240));
  }
  return res.json();
}
function el(type,text,cls){
  const node=document.createElement(type);
  if(text!=null)node.textContent=text;
  if(cls)node.className=cls;
  return node;
}
function button(text,action,cls){
  const node=el('button',text,cls); node.onclick=action;return node;
}
function listProjects(){
  const query=$('search').value.toLowerCase();
  const rows=projects.filter(p=>p.name.toLowerCase().includes(query));
  $('count').textContent=rows.length;
  $('projects').replaceChildren(...rows.map(p=>{
    const b=button('',()=>openSource(p),'project'), desc=el('div');
    b.title=p.name+' · '+p.id;
    const date=new Date(typeof p.date==='number'?p.date*1000:p.date);
    const info=[(p.count||0)+' shots',p.mode?.replaceAll('_',' '),date.toLocaleDateString(undefined,{month:'short',day:'numeric',year:'numeric'})];
    desc.append(el('strong',p.name),el('p',info.filter(Boolean).join('  ·  ')));
    b.append(el('i','▶'),desc,el('span','↗'));return b;
  }));
  if(!rows.length)$('projects').append(el('p',query?'No projects match this search.':'Processed matches will appear here. You can also import a clip.'));
}
async function library(){
  ++generation; video.pause();video.removeAttribute('src'); video.load(); current=null;
  $('studio').hidden=true;$('library').hidden=false;$('crumb').textContent='Project library';
  toast('');
  try{projects=await api('projects');listProjects();}catch(e){toast(e.message);}
}
$('home').onclick=$('back').onclick=$('refresh').onclick=library;
$('search').oninput=listProjects;
$('choose').onclick=$('import').onclick=()=>$('file').click();
$('file').onchange=e=>{if(e.target.files.length) openSource(e.target.files[0]);e.target.value='';};
window.ondragover=e=>{e.preventDefault();$('drop').hidden=false;};
window.ondragleave=e=>{if(!e.relatedTarget)$('drop').hidden=true;};
window.ondrop=e=>{
  e.preventDefault();$('drop').hidden=true;
  if(e.dataTransfer.files.length)openSource(e.dataTransfer.files[0]);
};
const player=s=>data.players.find(p=>p.id===s.player)?.name;
async function openSource(item){
  const ticket=++generation, local=item instanceof File;
  toast(local?'Preparing clip…':'Opening saved shots…',0);
  try{
    const form=new FormData();if(local)form.append('file',item);
    const result=await (local?api('import',form):api('projects/'+encodeURIComponent(item.id)));
    if(ticket!==generation)return;
    data=result; picks=[]; manual=false;bestOnly=false;
    shots=data.shots.map(s=>({...s,title:player(s)||'Snooker',footer:'Snooker 2026',color:'#ffd700',
      zoom:1,position:.5,style:'live_trajectory',enhance:false}));
    selected=new Set(local?[1]:[]);
    $('players').replaceChildren(new Option('All players',''),...data.players.map(p=>new Option(p.name,p.id)));
    $('filters').hidden=local;$('players').hidden=!data.players.length;
    $('ranking').textContent=local?'Imported clip':'Finding the best shots… You can pick shots now.';
    $('library').hidden=true;$('studio').hidden=false;$('crumb').textContent=item.name;
    toast('');focusShot(shots[0],false);
    if(local)return;
    api('players/'+data.key).then(catalog=>{
      if(ticket!==generation)return;
      data.players=catalog.labels;
      $('players').hidden=!data.players.length;
      $('players').append(...data.players.map(p=>new Option(p.name,p.id)));
      for(const s of shots){
        s.player=catalog.assignments[s.shot_id];
        if(!s.editedTitle&&player(s))s.title=player(s);
      }
      $('title').value=current.title;
      if(!playback)preview();
      drawList();
    }).catch(()=>{if(ticket===generation)toast('Player names unavailable. You can still edit the headline.');});
    const ranked=await api('best/'+data.key);
    if(ticket!==generation)return;
    picks=ranked.map((r,i)=>{
      const s=shots.find(s=>s.shot_id===r.shot_id);
      if(s){s.rank=i+1;s.reason=r.reasons?.[0]||r.category;}
      return s;
    }).filter(Boolean);
    $('ranking').textContent=picks.length?'Ranked by Best Shots · check shots to export.':'No ranked shots. Select from the match.';
    if(!manual && picks.length){
      bestOnly=true;selected=new Set(picks.slice(0,5).map(s=>s.shot_id));focusShot(picks[0],false);
    }else drawList();
  }catch(e){
    if(ticket===generation){toast(e.message);$('ranking').textContent='Select shots manually or reopen the project to retry.';}
  }
}
function visible(){
  return (bestOnly?picks:shots).filter(s=>!$('players').value||s.player===$('players').value);
}
function updateExport(){
  $('one').hidden=shots.length<2;
  $('one').disabled=busy;
  $('export').disabled=busy||!selected.size;
  $('export').textContent=busy?'Rendering…':'Export '+selected.size+(selected.size===1?' Short':' Shorts')+'　↗';
}
function drawList(){
  $('best').classList.toggle('active',bestOnly);$('all').classList.toggle('active',!bestOnly);
  $('best').disabled=!picks.length;
  const rows=visible();
  $('shots').replaceChildren(...rows.map(s=>{
    const row=el('div',null,s===current?'active':''), box=el('input');
    box.type='checkbox';box.checked=selected.has(s.shot_id);box.ariaLabel='Select shot '+s.shot_id;
    box.onchange=()=>{manual=true;if(box.checked)selected.add(s.shot_id);else selected.delete(s.shot_id);updateExport();};
    const b=button('Shot '+String(s.shot_id).padStart(2,'0'),()=>{manual=true;focusShot(s,true);});
    if(s.rank)b.append(el('b','#'+s.rank));
    b.append(el('p',[player(s),(s.end-s.start).toFixed(1)+' s'].filter(Boolean).join(' · ')));
    if(s.reason)b.append(el('p',s.reason));
    row.append(box,b);return row;
  }));
  if(!rows.length)$('shots').append(el('p','No shots here. Try All shots.'));
  updateExport();
}
$('best').onclick=()=>{manual=true;bestOnly=true;drawList();};
$('all').onclick=()=>{manual=true;bestOnly=false;drawList();};
$('players').onchange=()=>{
  manual=true;
  selected=new Set(visible().filter(s=>s.rank).slice(0,5).map(s=>s.shot_id));
  if(visible().length)focusShot(visible()[0],false);else drawList();
};
$('select').onclick=()=>{manual=true;visible().forEach(s=>selected.add(s.shot_id));drawList();};
$('clear').onclick=()=>{manual=true;selected.clear();drawList();};
function focusShot(s,play){
  current=s;playback=false;video.pause();
  $('return').hidden=true;$('overlay').hidden=false;$('edit').inert=false;
  $('heading').textContent='Shot '+String(s.shot_id).padStart(2,'0');
  $('label').textContent='SOURCE PREVIEW　 •　 9:16';
  for(const k of fields) $(k)[k==='enhance'?'checked':'value']=typeof s[k]==='number'?Number(s[k].toFixed(3)):s[k];
  const src='video/'+data.key;
  if(video.getAttribute('src')!==src)video.src=src;
  video.currentTime=s.start;
  preview();drawList();if(play)video.play().catch(()=>{});
}
function paint(){
  if(!video.videoWidth)return;
  const w=video.videoWidth,h=video.videoHeight,scale=Math.max(270/w,480/h);
  canvas.getContext('2d').drawImage(video,(270-w*scale)/2,(480-h*scale)/2,w*scale,h*scale);
}
function layout(){
  if(!current||!video.videoWidth)return;
  const aspect=video.videoWidth/video.videoHeight*16/9;
  const w=playback?1:Math.min(1,aspect)*current.zoom;
  const h=playback?1:Math.min(1,1/aspect)*current.zoom;
  Object.assign(video.style,{width:w*100+'%',height:h*100+'%',left:(1-w)*50+'%',
    top:(1-h)*current.position*100+'%',filter:!playback&&current.enhance?'saturate(1.12) contrast(1.06)':'none'});
  canvas.hidden=playback||current.style==='single';paint();
}
function preview(){
  layout();$('scale').textContent=current.zoom.toFixed(2)+'×';
  $('seek').min=current.start;$('seek').max=current.end;
  clearTimeout(overlayTimer);const id=++overlayId;
  overlayTimer=setTimeout(async()=>{
    if(!current)return;
    const res=await fetch('titles',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(current)});
    if(!res.ok||id!==overlayId)return;
    const blob=await res.blob();if(id!==overlayId)return;
    URL.revokeObjectURL($('overlay').src);$('overlay').src=URL.createObjectURL(blob);
  },80);
}
video.onloadedmetadata=()=>{
  if(playback){$('seek').min=0;$('seek').max=video.duration;}
  else if(current)video.currentTime=current.start;
  layout();
};
video.onseeked=paint;
video.onerror=()=>{if(video.hasAttribute('src'))toast('Preview unavailable for this codec. Try an H.264 MP4.');};
function tick(){
  if(!current)return;
  if(!playback&&video.currentTime>=current.end&&!video.paused){video.pause();video.currentTime=current.end;}
  $('seek').value=video.currentTime;$('time').textContent=Math.max(0,video.currentTime-Number($('seek').min)).toFixed(1)+' s';
  if(!video.paused){paint();requestAnimationFrame(tick);}
}
video.onplay=()=>{manual=true;$('play').textContent='Ⅱ Pause';tick();};
video.onpause=()=>{$('play').textContent='▶ Play';};
video.ontimeupdate=()=>{if(video.paused)tick();};
$('play').onclick=video.onclick=()=>{
  if(!video.paused)return video.pause();
  if(!playback&&(video.currentTime>=current.end-.04||video.currentTime<current.start))video.currentTime=current.start;
  video.play().catch(()=>{});
};
$('seek').oninput=()=>{manual=true;video.currentTime=+$('seek').value;};
for(const k of ['start','strike','end']){
  const label=el('label',k[0].toUpperCase()+k.slice(1)), input=el('input');
  input.type='number';input.step='.001';input.min=0;input.id=k;
  label.append(input,button('Set here',()=>{input.value=video.currentTime.toFixed(3);input.oninput();}));
  document.querySelector('.times').append(label);
}
for(const k of fields) $(k).oninput=()=>{
  manual=true;
  if(k==='title')current.editedTitle=true;
  current[k]=$(k).type==='checkbox'?$(k).checked:['number','range'].includes($(k).type)?Number($(k).value):$(k).value;
  if(['start','strike','end'].includes(k)){
    video.pause();
    if(k!=='end'||current[k]<current.start||current[k]>data.duration)video.currentTime=current[k];
    else video.currentTime=Math.max(current.start,current[k]-.04);
    drawList();
  }
  preview();
};
$('apply').onclick=()=>{
  for(const s of shots)if(selected.has(s.shot_id))
    for(const k of ['color','footer','zoom','position','enhance','style'])s[k]=current[k];
  toast('Style copied. Titles and timing kept separately.');
};
$('return').onclick=()=>focusShot(current,false);
$('close').onclick=()=>$('progress').hidden=true;
async function render(edits){
  if(!edits.length||busy)return;
  busy=true;manual=true;updateExport();
  try{
    const token=await api('export/'+data.key,edits);
    $('progress').hidden=false;$('outputs').replaceChildren();$('close').disabled=true;
    $('folder').onclick=()=>api('exports/'+token+'/open').catch(e=>toast(e.message));
    while(true){
      const state=await api('exports/'+token);
      $('status').textContent=(state.status==='done'?'Ready':state.status==='failed'?'Stopped':'Rendering')+' · '+state.files.length+' / '+state.total;
      state.files.forEach((file,i)=>{
        if(i<$('outputs').children.length)return;
        $('outputs').append(button('▶ '+file,()=>{
          const url='exports/'+token+'/'+i;
          if(!current||$('studio').hidden){window.open(url);return;}
          playback=true;video.src=url;$('overlay').hidden=true;$('return').hidden=false;$('edit').inert=true;
          $('label').textContent='FINISHED SHORT　 •　 '+file;video.play().catch(()=>{});
        }));
      });
      if(state.status==='failed')throw Error(state.error);
      if(state.status==='done')break;
      await new Promise(resolve=>setTimeout(resolve,900));
    }
  }catch(e){toast(e.message,8500);}
  finally{busy=false;$('close').disabled=false;updateExport();}
}
$('export').onclick=()=>render(shots.filter(s=>selected.has(s.shot_id)));
$('one').onclick=()=>render([current]);
setInterval(()=>fetch('style.css',{cache:'no-store'}).catch(()=>{}),30000);
library();
