(function(){
  'use strict';
  const $=id=>document.getElementById(id), E=window.MazeEngine, data=window.MIND_MAZE_DATA;
  if(!data || !Array.isArray(data.trials) || !data.trials.length){
    $('error').hidden=false;$('error').textContent='Prediction data is unavailable. Keep replay_data.js beside this file, or run the evaluation script to create it.';
    document.querySelectorAll('button,select').forEach(el=>el.disabled=true);return;
  }
  let trials=[],index=0,timer=null,states={always:E.initial(),gated:E.initial()},history=[];
  const pct=x=>x===null?'—':(x*100).toFixed(1)+'%';
  for(let s=1;s<=9;s++){
    const option=document.createElement('option'); option.value=s;
    option.textContent='A'+String(s).padStart(2,'0')+' · session E';$('subject').append(option);
  }
  $('threshold').textContent='Confidence ≥ '+pct(data.threshold);
  $('test-n').textContent=data.trials.length.toLocaleString()+' trials';
  const p=data.metrics.policies;
  const metrics=[['Commands accepted',p[0].coverage,p[1].coverage,true],['Accuracy among accepted',p[0].accepted_accuracy,p[1].accepted_accuracy,true],['Correct commands',p[0].correct,p[1].correct,false],['Wrong commands',p[0].wrong,p[1].wrong,false],['Skipped commands',p[0].skipped,p[1].skipped,false],['Wrong / all trials',p[0].wrong_per_total,p[1].wrong_per_total,true]];
  for(const [name,a,b,isPercent] of metrics){const tr=document.createElement('tr');for(const v of [name,isPercent?pct(a):a.toLocaleString(),isPercent?pct(b):b.toLocaleString()]){const td=document.createElement('td');td.textContent=v;tr.append(td);}$('results').append(tr);}
  function draw(id,s){
    const ctx=$(id).getContext('2d'), cell=60;
    ctx.clearRect(0,0,780,540);
    for(let y=0;y<E.GRID.length;y++)for(let x=0;x<E.GRID[y].length;x++){
      ctx.fillStyle=E.GRID[y][x]==='#'?'#173743':'#f1f3ec';ctx.fillRect(x*cell,y*cell,cell,cell);
      if(E.GRID[y][x]!=='#'){ctx.strokeStyle='#e0e6dc';ctx.strokeRect(x*cell+.5,y*cell+.5,cell-1,cell-1);}
      if(E.GRID[y][x]==='S'){ctx.fillStyle='#7a9293';ctx.font='bold 12px sans-serif';ctx.fillText('START',x*cell+9,y*cell+51);}
      if(E.GRID[y][x]==='E'){ctx.fillStyle='#e5b743';ctx.font='35px sans-serif';ctx.fillText('★',x*cell+12,y*cell+38);}
    }
    ctx.strokeStyle='#157d8035';ctx.lineWidth=9;ctx.lineJoin='round';ctx.beginPath();
    s.trail.forEach(([x,y],i)=>i?ctx.lineTo(x*cell+30,y*cell+30):ctx.moveTo(x*cell+30,y*cell+30));ctx.stroke();
    const x=s.x*cell+30,y=s.y*cell+28;
    ctx.fillStyle='#0a555b';ctx.beginPath();ctx.arc(x,y+3,23,0,Math.PI*2);ctx.fill();
    ctx.fillStyle='#24a5a2';ctx.beginPath();ctx.arc(x,y,22,0,Math.PI*2);ctx.fill();
    for(const dx of [-7,8]){ctx.fillStyle='white';ctx.beginPath();ctx.ellipse(x+dx,y-5,6,8,0,0,Math.PI*2);ctx.fill();ctx.fillStyle='#15343e';ctx.beginPath();ctx.arc(x+dx+1,y-5,3,0,Math.PI*2);ctx.fill();}
  }
  function paint(){
    for(const mode of ['always','gated']){
      const s=states[mode];draw(mode+'-canvas',s);$(mode+'-action').textContent=s.last;
      $(mode+'-action').className='action'+(s.last.startsWith('Wait')?' wait':s.last.includes('wrong')?' wrong':'');
      $(mode+'-counters').replaceChildren();
      for(const [name,key] of [['Correct','correct'],['Wrong','wrong'],['Skipped','skipped'],['Wall blocks','blocked']]){
        const el=document.createElement('div'),b=document.createElement('strong'),label=document.createElement('span');b.textContent=s[key];label.textContent=name;el.append(b,label);$(mode+'-counters').append(el);
      }
    }
    $('progress').textContent=index+' / '+trials.length+' trials';
    $('step').disabled=index>=trials.length;$('play').disabled=index>=trials.length;
    $('history').replaceChildren();
    if(!history.length){const li=document.createElement('li');li.textContent='No commands played yet.';$('history').append(li);}
    for(const item of history.slice(-5).reverse()){
      const li=document.createElement('li'),a=document.createElement('span'),b=document.createElement('span');
      a.textContent=item.id;b.textContent=E.DIRECTIONS[item.prediction]+' · '+pct(item.confidence)+' · '+(item.confidence>=data.threshold?'accepted':'skipped');li.append(a,b);$('history').append(li);
    }
  }
  function pause(){if(timer)clearInterval(timer);timer=null;$('play').textContent='▶ Play';}
  function reset(){pause();trials=data.trials.filter(t=>t.subject===Number($('subject').value));index=0;states={always:E.initial(),gated:E.initial()};history=[];for(const id of ['label','prediction','confidence'])$(id).textContent='—';$('meter').style.width='0';$('trialid').textContent='Press Step or Play to begin';$('example-note').textContent='Sequential replay starts with the first eligible trial.';paint();}
  function step(){
    if(index>=trials.length){pause();return;}
    const t=trials[index++];states.always=E.advance(states.always,t,0);states.gated=E.advance(states.gated,t,data.threshold);history.push(t);
    $('label').textContent=data.labels[t.label];$('prediction').textContent=data.labels[t.prediction]+' '+['←','→','↑','↓'][t.prediction];$('confidence').textContent=pct(t.confidence);$('meter').style.width=pct(t.confidence);$('trialid').textContent=t.id;paint();if(index>=trials.length)pause();
  }
  function play(){if(timer){pause();return;}if(index>=trials.length)return;$('play').textContent='Ⅱ Pause';timer=setInterval(step,Number($('speed').value));}
  $('play').onclick=play;$('step').onclick=()=>{pause();step();};$('reset').onclick=reset;$('subject').onchange=reset;
  $('speed').onchange=()=>{if(timer){pause();play();}};
  $('view').onchange=()=>{const v=$('view').value;$('always-card').hidden=v==='gated';$('gated-card').hidden=v==='always';$('mazes').classList.toggle('single',v!=='both');};
  for(const kind of ['correct','wrong','wait'])$('example-'+kind).onclick=()=>{
    reset();const found=trials.findIndex(t=>kind==='wait'?t.confidence<data.threshold:(t.confidence>=data.threshold && ((t.prediction===t.label)===(kind==='correct'))));
    if(found<0){$('example-note').textContent='No example of this type exists for this participant.';return;}
    index=found;step();$('example-note').textContent='Illustrative jump to trial '+(found+1)+'. Counters include only commands played after this reset.';
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});
  reset();
})();
