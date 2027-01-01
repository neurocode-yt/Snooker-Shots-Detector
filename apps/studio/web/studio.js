'use strict';
const $ = id => document.getElementById(id);
const video = document.querySelector('#screen video'), canvas = document.querySelector('#screen canvas');
const fields = ['title','color','footer','show_shot_number','zoom','position','enhance','style','start','strike','end'];
let projects=[], shots=[], picks=[], selected=new Set(), current, data, bestOnly=false;
let generation=0, manual=false, playback=false, busy=false, toastTimer, overlayTimer, overlayId=0;
let offset=0, proxyEnd=0;
const absoluteTime=()=>video.currentTime+(playback?0:offset);
function rank(rows){
  shots.forEach(s=>{delete s.rank;delete s.reason;});
  picks=rows.map((r,i)=>{
    const s=shots.find(s=>s.shot_id===r.shot_id);
    if(s){s.rank=i+1;s.reason=r.reasons?.[0]||r.category;}
    return s;
  }).filter(Boolean);
  if(!manual&&picks.length){
    bestOnly=true;selected=new Set(picks.slice(0,5).map(s=>s.shot_id));
  }
}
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
      show_shot_number:false,zoom:1,position:.5,style:'live_trajectory',enhance:false}));
    selected=new Set(local?[1]:[]);
    $('players').replaceChildren(new Option('All players',''),...data.players.map(p=>new Option(p.name,p.id)));
    $('filters').hidden=local;$('players').hidden=!data.players.length;
    $('ranking').textContent=local?'Imported clip':'Finding the best shots… You can pick shots now.';
    $('library').hidden=true;$('studio').hidden=false;$('crumb').textContent=item.name;
    data.local=local;
    if(!local)rank(data.candidates);
    toast('');focusShot(picks[0]||shots[0],false);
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
    rank(ranked);
    $('ranking').textContent=picks.length?picks.length+' candidates from '+shots.length+' shots · score changes need review.':'No ranked shots. Select from the match.';
    if(!manual && picks.length && picks[0]!==current)focusShot(picks[0],false);
    else drawList();
  }catch(e){
    if(ticket===generation){toast(e.message);$('ranking').textContent='Select shots manually or reopen the project to retry.';}
  }
}
function visible(){
  return (bestOnly?picks:shots).filter(s=>!$('players').value||s.player===$('players').value);
}
function updateExport(){
  $('draft').disabled=busy;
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
  $('draw').hidden=false;
  $('draw').textContent=s.paths?'Edit paths':'Draw paths';
  $('draft').hidden=false;
  current=s;playback=false;video.pause();
  $('return').hidden=true;$('overlay').hidden=false;$('edit').inert=false;
  $('heading').textContent='Shot '+String(s.shot_id).padStart(2,'0');
  $('label').textContent='SOURCE PREVIEW　 •　 9:16';
  for(const k of fields) $(k)[$(k).type==='checkbox'?'checked':'value']=typeof s[k]==='number'?Number(s[k].toFixed(3)):s[k];
  const proxy=!data.local && s.end-s.start<=176;
  offset=proxy?Math.max(0,s.start-1):0;
  proxyEnd=proxy?Math.min(data.duration,s.end+1):data.duration;
  const src=proxy?'preview/'+data.key+'/'+s.shot_id+'?start='+offset+'&end='+proxyEnd:'video/'+data.key;
  if(video.getAttribute('src')!==src||video.error){
    $('label').textContent='Preparing shot '+s.shot_id+'…';
    canvas.getContext('2d').clearRect(0,0,270,480);
    $('overlay').removeAttribute('src');
    video.src=src;
  }
  video.currentTime=s.start-offset;
  preview();drawList();if(play)video.play().catch(()=>{});
}
function paint(){
  if(!video.videoWidth||video.readyState<2)return;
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
  else if(current)video.currentTime=current.start-offset;
  layout();
};
video.onseeked=paint;
video.onloadeddata=()=>{if(!playback)$('label').textContent='SHOT '+current.shot_id+'　 •　 SOURCE PREVIEW';paint();};
video.onerror=()=>{
  if(!video.hasAttribute('src'))return;
  $('label').textContent='Preview failed';
  toast('Could not load the video. Check the source or reopen Snooker Shorts if disconnected.',8500);
};
function tick(){
  if(!current)return;
  if(!playback&&absoluteTime()>=current.end&&!video.paused){video.pause();video.currentTime=current.end-offset;}
  $('seek').value=absoluteTime();$('time').textContent=Math.max(0,absoluteTime()-Number($('seek').min)).toFixed(1)+' s';
  if(!video.paused){paint();requestAnimationFrame(tick);}
}
video.onplay=()=>{manual=true;$('play').textContent='Ⅱ Pause';tick();};
video.onpause=()=>{$('play').textContent='▶ Play';};
video.ontimeupdate=()=>{if(video.paused)tick();};
$('play').onclick=video.onclick=()=>{
  if(!video.paused)return video.pause();
  if(!playback&&(video.error||current.start<offset||current.end>proxyEnd+.05))return focusShot(current,true);
  if(!playback&&(absoluteTime()>=current.end-.04||absoluteTime()<current.start))video.currentTime=current.start-offset;
  video.play().catch(()=>{});
};
$('seek').oninput=()=>{manual=true;video.currentTime=+$('seek').value-(playback?0:offset);};
for(const k of ['start','strike','end']){
  const label=el('label',k[0].toUpperCase()+k.slice(1)), input=el('input');
  input.type='number';input.step='.001';input.min=0;input.id=k;
  label.append(input,button('Set here',()=>{input.value=absoluteTime().toFixed(3);input.oninput();}));
  document.querySelector('.times').append(label);
}
for(const k of fields) $(k).oninput=()=>{
  manual=true;
  if(k==='title')current.editedTitle=true;
  current[k]=$(k).type==='checkbox'?$(k).checked:['number','range'].includes($(k).type)?Number($(k).value):$(k).value;
  if(['start','strike','end'].includes(k)){
    video.pause();
    video.currentTime=Math.max(0,current[k]-offset-(k==='end'?.04:0));
    drawList();
  }
  preview();
};
$('apply').onclick=()=>{
  for(const s of shots)if(selected.has(s.shot_id))
    for(const k of ['color','footer','show_shot_number','zoom','position','enhance','style'])s[k]=current[k];
  toast('Style copied. Titles and timing kept separately.');
};
$('return').onclick=()=>focusShot(current,false);
$('close').onclick=()=>$('progress').hidden=true;
function connectFolder(token){
  $('folder').hidden=false;
  $('folder').disabled=false;
  $('folder').onclick=()=>api('exports/'+token+'/open',{}).catch(e=>toast(e.message));
}
const viewer=$('viewer'), movie=viewer.querySelector('video');
$('dismiss').onclick=()=>viewer.close();
viewer.onclose=()=>{movie.pause();movie.removeAttribute('src');movie.load();};
function playExport(token,i,file){
  video.pause();
  toast('');
  $('movie-name').textContent=file;
  $('movie-error').textContent='';
  $('native').onclick=async()=>{
    movie.pause();
    try{await api('exports/'+token+'/play/'+i,{});viewer.close();}
    catch(e){$('movie-error').textContent=e.message;}
  };
  movie.onerror=()=>{
    if(viewer.open)$('movie-error').textContent='Video could not load. Try Open in Windows.';
  };
  movie.src='exports/'+token+'/'+i;
  viewer.showModal();
  movie.play().catch(e=>{
    if(viewer.open&&!movie.error&&e.name!=='AbortError')
      $('movie-error').textContent='Press Play or choose Open in Windows.';
  });
}
async function latestExport(){
  try{
    const last=await api('latest-export');
    if(busy)return;
    if(!last)return toast('No completed Shorts in the export folder yet.');
    connectFolder(last.token);
    $('progress').hidden=false;
    $('status').textContent='Latest export';
    $('outputs').replaceChildren(...last.files.map((file,i)=>
      button('▶ '+file,()=>playExport(last.token,i,file))));
  }catch(e){toast(e.message);}
}
$('latest').onclick=latestExport;
async function render(edits,draft=false){
  if(!edits.length||busy)return;
  const origin=current, ticket=generation;
  video.pause();
  busy=true;manual=true;updateExport();
  $('progress').hidden=false;$('outputs').replaceChildren();$('close').disabled=true;
  $('folder').hidden=draft;
  $('folder').disabled=true;$('status').textContent=draft?'Preparing preview…':'Starting export…';
  try{
    const token=await api('export/'+data.key+(draft?'?draft=true':''),edits);
    if(!draft)connectFolder(token);
    while(true){
      const state=await api('exports/'+token);
      $('status').textContent=(draft?'Preview · ':'')+(state.status==='done'?'Ready':state.status==='failed'?'Stopped':state.shot_id?'Rendering shot '+state.shot_id:'Preparing')+' · '+state.files.length+' / '+state.total;
      state.files.forEach((file,i)=>{
        if(i<$('outputs').children.length)return;
        const paths=state.reports?.[i]?.paths;
        const note=paths===true?' · Paths included':paths===false?' · No reliable paths':'';
        $('outputs').append(button('▶ '+file+note,()=>{
          const url='exports/'+token+'/'+i;
          if(!draft||!current||$('studio').hidden)return playExport(token,i,file);
          playback=true;video.src=url;$('overlay').hidden=true;$('return').hidden=false;$('edit').inert=true;
          $('draw').hidden=$('draft').hidden=true;
          $('label').textContent=(draft?'PREVIEW':'FINISHED SHORT')+'　 •　 '+file+note;video.play().catch(()=>{});
        }));
      });
      if(state.status==='failed')throw Error(state.error);
      if(state.status==='done'){
        if(state.needs_paths?.length){
          $('folder').hidden=draft||!state.files.length;
          $('status').textContent=(draft?'Preview needs paths':state.files.length+' exported · '+state.needs_paths.length+' need paths');
          for(const item of state.needs_paths){
            $('outputs').append(button('Shot '+item.id+' · '+item.message,()=>{
              if(ticket!==generation)return toast('Reopen the original project to edit this shot.');
              $('progress').hidden=true;
              manual=true;
              const shot=shots.find(s=>s.shot_id===item.id);
              if(current!==shot||playback)focusShot(shot,false);
              if(item.draw)openBoard();
              else toast(item.message);
            }));
          }
        }
        if(draft&&state.files.length&&current===origin&&ticket===generation)$('outputs').firstElementChild.click();
        break;
      }
      await new Promise(resolve=>setTimeout(resolve,900));
    }
  }catch(e){
    $('status').textContent=draft?'Preview stopped':'Export stopped';
    $('outputs').append(el('p',e instanceof TypeError?'Desktop server disconnected. Reopen Snooker Shorts to retry.':e.message));
  }
  finally{busy=false;$('close').disabled=false;updateExport();}
}
$('export').onclick=()=>render(shots.filter(s=>selected.has(s.shot_id)));
$('one').onclick=()=>render([current]);
$('draft').onclick=()=>render([current],true);
const editor=$('path-editor'), board=$('board'), frameTime=$('path-time');
const ballColors={red:'#ff4242',yellow:'#ffe02c',green:'#54eb8a',brown:'#bf7950',blue:'#409aff',pink:'#ff91cc',black:'#121212'};
let paths, activePath;
function openBoard(){
  manual=true;
  video.pause();
  paths=structuredClone(current.paths||{cue:[],target:[],color:'red'});
  activePath='cue';
  $('ball-color').value=paths.color;
  frameTime.min=current.start;
  frameTime.max=current.end;
  frameTime.value=current.start;
  video.currentTime=current.start-offset;
  editor.showModal();
  drawBoard();
}
function drawBoard(){
  if(!editor.open)return;
  $('cue-path').setAttribute('aria-pressed',activePath==='cue');
  $('target-path').setAttribute('aria-pressed',activePath==='target');
  $('cue-path').textContent='White · '+paths.cue.length;
  $('target-path').textContent='Object ball · '+paths.target.length;
  $('undo-point').disabled=!paths[activePath].length;
  $('save-path').disabled=paths.cue.length<2||paths.target.length<2;
  $('path-help').textContent=activePath==='cue'
    ?'Click the white ball center, contact, then any turns and finish. Switch to Object ball next.'
    :'Choose the ball color. Click its starting center, any turns, then the pocket or finish.';
  if(video.readyState<2||video.seeking)return;
  board.width=video.videoWidth;
  board.height=video.videoHeight;
  const ctx=board.getContext('2d'), w=board.width,h=board.height,r=w*.004;
  ctx.drawImage(video,0,0,w,h);
  ctx.lineCap=ctx.lineJoin='round';
  for(const key of ['cue','target']){
    const color=key==='cue'?'white':ballColors[paths.color];
    const points=paths[key].map(([x,y])=>[x*w,y*h]);
    if(!points.length)continue;
    ctx.beginPath();
    for(const p of points)ctx.lineTo(...p);
    if(points.length>1){
      const [x,y]=points.at(-1),[a,b]=points.at(-2),angle=Math.atan2(y-b,x-a);
      for(const t of [angle-.45,angle+.45]){
        ctx.moveTo(x,y);
        ctx.lineTo(x-5*r*Math.cos(t),y-5*r*Math.sin(t));
      }
    }
    for(const [x,y] of points){ctx.moveTo(x+r,y);ctx.arc(x,y,r,0,2*Math.PI);}
    ctx.strokeStyle=color===ballColors.black?'white':'black';
    ctx.lineWidth=1.6*r;ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=.9*r;ctx.stroke();
  }
}
$('draw').onclick=openBoard;
video.addEventListener('seeked',drawBoard);
video.addEventListener('loadeddata',drawBoard);
frameTime.oninput=()=>{video.currentTime=Number(frameTime.value)-offset;};
board.onclick=e=>{
  if(video.readyState<2||video.seeking||paths[activePath].length>=64)return;
  const rect=board.getBoundingClientRect();
  paths[activePath].push([(e.clientX-rect.left)/rect.width,(e.clientY-rect.top)/rect.height]);
  drawBoard();
};
for(const key of ['cue','target'])$(key+'-path').onclick=()=>{activePath=key;drawBoard();};
$('ball-color').onchange=e=>{paths.color=e.target.value;drawBoard();};
$('undo-point').onclick=()=>{paths[activePath].pop();drawBoard();};
$('cancel-path').onclick=()=>editor.close();
function setPaths(value){
  current.paths=value;
  $('draw').textContent=value?'Edit paths':'Draw paths';
  current.style=$('style').value='live_trajectory';
  editor.close();
  video.currentTime=current.start-offset;
  preview();
  toast('Use Preview Short with effects to see the rendered paths.');
}
$('save-path').onclick=()=>setPaths(paths);
$('auto-path').onclick=()=>setPaths(null);
window.addEventListener('pagehide',e=>{if(!e.persisted)navigator.sendBeacon('close');});
library().then(()=>{
  const id=new URLSearchParams(location.search).get('project');
  const project=projects.find(p=>p.id===id);
  if(project)openSource(project);
  if(location.search==='?latest=1')latestExport();
});
