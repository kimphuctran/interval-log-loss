'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const {cells, kl} = window.RESULTS;
  const labels = {joint:'Joint filter',bayes:'Bayes mixture',ray:'Ray scaling',volume:'Replay',temp:'Temperature'};
  const colors = {joint:'#00877a',bayes:'#d95733',ray:'#535fc9',volume:'#945687',temp:'#57758b'};
  const tags = {joint:'Filter',bayes:'Bayes',ray:'Ray',volume:'Replay',temp:'Temp.'};
  const keys = Object.keys(labels);
  const stroke = {joint:'',bayes:'',ray:'5 4',volume:'8 3 2 3',temp:'2 3'};
  const show = new Set(['joint','ray','bayes']);
  const swatch = k => '<i class="swatch" style="--color:'+colors[k]+'"></i>';
  const signed = (v, digits=2) => (v>0?'+':'')+v.toFixed(digits).replace('-', '−');
  const range = a => a.map(x=>signed(x,2)).join(' to ');
  let c, digits=false, t=0, lines, budget, step, left, y, x;
  const fmt = n => n.toLocaleString('en-US');
  const plot = $('plot');

  function update() {
    c=cells.find(o=>o.model===$('model').value&&o.data===$('corpus').value);
    const a=c.methods.joint, r=c.methods.ray, trace=c.trace;
    budget=digits?0.1:0.5;
    $('all').setAttribute('aria-pressed',String(!digits));
    $('digits').setAttribute('aria-pressed',String(digits));
    $('limit').textContent='Limit '+budget.toFixed(1)+' nats';
    const count=digits?c.digitPassages:c.n, key=digits?'dbad':'bad';
    const group=digits?'Digit':'Global';
    $('stats').innerHTML=
      '<div class="stat"><p>'+group+' budget breaches</p><div class="val good">'+a[key]+' <small>/ '+count+' passages</small></div><p>Replay '+c.methods.volume[key]+' · Bayes '+c.methods.bayes[key]+'</p></div>'+
      '<div class="stat"><p>Perplexity change · all tokens</p><div class="val '+(a.pplPct<0?'good':'')+'">'+signed(a.pplPct)+'%</div><p>Reference '+c.basePpl.toFixed(2)+' → Filter '+(c.basePpl*(1+a.pplPct/100)).toFixed(2)+'</p></div>'+
      '<div class="stat"><p>Proposed increases retained</p><div class="val">'+a.share.toFixed(1)+'%</div><div class="track"><div style="width:'+a.share+'%"></div></div><p>Ray scaling '+r.share.toFixed(1)+'% · all tokens</p></div>';
    $('comparison').innerHTML=keys.map(k=>{
      const m=c.methods[k];
      return '<tr class="'+(k==='joint'?'active':'')+'"><th scope="row">'+swatch(k)+labels[k]+'</th><td>'+signed(m.delta)+'</td><td>'+signed(m.pplPct)+'%</td><td>'+m.bad+' / '+c.n+'</td><td>'+m.dbad+' / '+c.digitPassages+'</td><td>'+(m.share==null?'—':m.share.toFixed(1)+'%')+'</td></tr>';
    }).join('');
    $('scopeNote').textContent=$('model').selectedOptions[0].text+' · '+($('corpus').selectedOptions[0].dataset.english || $('corpus').selectedOptions[0].text)+' · 3,840 scored tokens including '+fmt(c.digitTokens)+' with digits. Negative changes indicate lower loss.';
    $('inference').textContent='Joint filter vs. reference, 95% paired bootstrap interval in mnats/token: '+range(c.ci)+'. With Bonferroni adjustment across the nine comparisons: '+range(c.ci9)+'.';
    const z=kl.find(o=>o.model===c.model);
    $('kl').textContent='In the separate WikiText-2 comparison for '+$('model').selectedOptions[0].text+', KL projection changed loss by '+signed(z.delta)+' mnats/token, versus '+signed(z.jointDelta)+' for the joint filter. Both met both budgets. KL projection reversed at least one proposed change in '+z.flipPct.toFixed(1)+'% of steps ('+z.flipPct1e4.toFixed(1)+'% above the 0.0001 threshold). The joint filter had no reversals. These figures come from paired reruns. The first Qwen batch differs slightly from the original run.';
    lines={};
    for(const k of keys) {
      let d=0;
      lines[k]=trace[k].map((v,i)=>d=Math.max(0,d+(digits&&!trace.digit[i]?0:v)));
    }
    t=digits?lines.bayes.indexOf(Math.max(...lines.bayes)):trace.end-1;
    const desc=digits?(trace.digit.some(Boolean)?'Only tokens with an ASCII digit add to the digit counter. Other tokens leave it unchanged.':'This passage contains no digit tokens. Its digit counter stays at zero.'):'The largest Bayes excess spans steps '+trace.start+'–'+trace.end+'.';
    $('explain').innerHTML='<code>'+trace.id+'</code> · Selected for the largest global Bayes excess among 120 passages. '+desc+' Short ticks mark digit tokens. Hover, tap or use ← → to inspect a step.';
    draw();
  }
  function legend() {
    $('choices').innerHTML=keys.map(k=>'<button type="button" data-m="'+k+'" aria-pressed="'+show.has(k)+'">'+swatch(k)+labels[k]+'</button>').join('');
    $('choices').onclick=e=>{
      const btn=e.target.closest('button');
      if(!btn)return;
      const k=btn.dataset.m;
      if(show.has(k)&&show.size===1)return;
      if(show.has(k))show.delete(k);else show.add(k);
      btn.setAttribute('aria-pressed',String(show.has(k)));draw();
    };
  }
  function draw(){
    const w=plot.clientWidth, h=plot.clientHeight;
    if(!w||!c)return;
    const top=25, bottom=h-29, right=w-12;
    left=w<470?34:42;step=(right-left)/31;
    const maxY=Math.max(1.12*budget,...[...show].flatMap(k=>lines[k]));
    const spacing=[.025,.05,.1,.15,.2,.25,.5,1,1.5,2,2.5,3,4,5,6,8,10].find(v=>v*5>=maxY)||Math.ceil(maxY/5);
    const ticks=Math.ceil(maxY/spacing);
    x=i=>left+step*i;
    y=v=>bottom-(bottom-top)*v/(ticks*spacing);
    const label=(xx,yy,s,anchor='start',cls='')=>'<text class="'+cls+'" x="'+xx+'" y="'+yy+'" text-anchor="'+anchor+'">'+s+'</text>';
    const path=(p,color,dash,width)=>'<path d="'+p+'" stroke="'+color+'" fill="none" stroke-width="'+width+'" stroke-linejoin="round" stroke-linecap="round" stroke-dasharray="'+dash+'"/>';
    const hline=(v,col,dash='')=>path('M'+left+' '+y(v)+' H'+right,col,dash,1);
    let s='<svg viewBox="0 0 '+w+' '+h+'" aria-hidden="true">'+label(left,14,'Excess loss · nats')+label(right,14,'Scored token','end');
    s+='<rect fill="#e1f5ef" x="'+left+'" y="'+y(budget)+'" width="'+(right-left)+'" height="'+(bottom-y(budget))+'"/>';
    if(!digits&&show.has('bayes')){
      const lo=Math.max(left,x(c.trace.start-1)-step/2),hi=Math.min(right,x(c.trace.end-1)+step/2);
      s+='<rect x="'+lo+'" y="'+top+'" width="'+(hi-lo)+'" height="'+(bottom-top)+'" fill="#fc916c" opacity=".10"/>';
    }
    for(let i=0;i<=ticks;i++){
      const v=i*spacing;
      s+=hline(v,'#dbe6ea')+label(left-8,y(v)+4,String(+v.toFixed(3)),'end');
    }
    for(const i of (w<510?[0,7,15,23,31]:[0,3,7,11,15,19,23,27,31]))s+=label(x(i),h-9,i+1,'middle');
    c.trace.digit.forEach((v,i)=>{if(v)s+=path('M'+x(i)+' '+(bottom+2)+'v4','#00877a','',2)});
    s+=hline(budget,'#ad6412','5 4');
    for(const k of ['volume','temp','bayes','ray','joint'])if(show.has(k)){
      s+=path(lines[k].map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' '),colors[k],stroke[k],k==='joint'?2.9:2.2);
    }
    plot.innerHTML=s+'<g id="cursor"></g></svg>';
    probe(t);
  }
  function probe(i){
    t=Math.min(31,Math.max(0,i));
    const xx=x(t);
    const active=keys.filter(k=>show.has(k));
    $('cursor').innerHTML='<path d="M'+xx+' 22V'+y(0)+'" stroke="#718493" stroke-dasharray="3 4"/>'+active.slice().reverse().map(k=>'<circle cx="'+xx+'" cy="'+y(lines[k][t])+'" r="4.3" stroke="white" stroke-width="1.5" fill="'+colors[k]+'"/>').join('');
    $('readout').innerHTML='<strong>Step '+(t+1)+(c.trace.digit[t]?' · digit':'')+'</strong>'+active.map(k=>'<span>'+swatch(k)+tags[k]+' '+lines[k][t].toFixed(3)+'</span>').join('');
    plot.setAttribute('aria-valuenow',t+1);
    plot.setAttribute('aria-valuetext',$('readout').innerText.replaceAll('\n',', ')+' nats');
  }
  function point(e){probe(Math.round((e.clientX-plot.getBoundingClientRect().left-left)/step))}
  plot.onpointermove=point;plot.onpointerdown=point;
  plot.onkeydown=e=>{
    const jump={ArrowLeft:t-1,ArrowRight:t+1,Home:0,End:31};
    if(e.key in jump){e.preventDefault();probe(jump[e.key]);}
  };
  $('model').onchange=$('corpus').onchange=update;
  $('all').onclick=()=>{digits=false;update()};
  $('digits').onclick=()=>{digits=true;update()};
  $('csv').onclick=()=>{
    const rows=[['model','corpus','method','passages','digit_passages','delta_mnats_per_token','perplexity_change_percent','global_breaches','digit_breaches','max_global_nats','max_digit_nats','retained_percent','joint_ci95_lower','joint_ci95_upper','joint_bonf_lower','joint_bonf_upper']];
    for(const a of cells)for(const k of keys){
      const m=a.methods[k];
      rows.push([a.model,a.data,labels[k],a.n,a.digitPassages,m.delta,m.pplPct,m.bad,m.dbad,m.mx,m.dmx,m.share,...(k==='joint'?[...a.ci,...a.ci9]:['','','',''])]);
    }
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'}));
    a.download='interval-log-loss.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  function route(){
    const view=['sandbox','method'].includes(location.hash.slice(1))?location.hash.slice(1):'results';
    for(const el of $('views').querySelectorAll('a')){
      const id=el.hash.slice(1);$(id).hidden=id!==view;
      if(id===view)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');
    }
    if(view==='results')draw();
    window.scrollTo(0,0);
  }
  $('views').addEventListener('click',e=>{if(e.target.closest('a')&& !e.ctrlKey&&!e.metaKey&&!e.shiftKey){e.preventDefault();history.pushState(null,'',e.target.closest('a').hash);route();}});
  window.addEventListener('hashchange',route);
  legend();update();route();new ResizeObserver(draw).observe(plot);
})();
