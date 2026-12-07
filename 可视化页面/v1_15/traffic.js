'use strict';
const colors=['#ffbd69','#ae9aff','#ff82b2','#59d9ff','#64dbc1'];
const byId=id=>document.getElementById(id);
function chart(canvas, series, index, step, unit, reference = null) {
  const width = canvas.clientWidth, height = canvas.clientHeight, scale = devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const left = 65, right = width - 18, top = 26, bottom = height - 30;
  const values = series.flat().filter(value => value !== null);
  if (reference !== null) values.push(reference);
  const low = Math.min(...values, ...(reference === null ? [0] : []));
  const high = Math.max(...values) + Math.max((Math.max(...values) - low) * 0.08, 0.01);
  const x = i => left + (right - left) * i / Math.max(series[0].length - 1, 1);
  const y = value => bottom - (bottom - top) * (value - low) / (high - low);
  function line(x1, y1, x2, y2, color) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  ctx.font = '12px system-ui';
  ctx.fillStyle = '#a1b6c6';
  ctx.fillText(unit, 4, 14);
  for (let i = 0; i <= 4; i++) {
    const value = low + (high - low) * i / 4;
    line(left, y(value), right, y(value), '#304658');
    ctx.fillText(value.toFixed(reference === null ? 2 : 1), 5, y(value) + 4);
  }
  for (let i = 0; i <= 4; i++) {
    const slot = Math.round((series[0].length - 1) * i / 4);
    ctx.textAlign = ['left', 'center', 'center', 'center', 'right'][i];
    ctx.fillText((slot * step / 60).toFixed(1) + ' 分', x(slot), height - 9);
  }
  if (reference !== null) {
    ctx.setLineDash([5, 4]);
    line(left, y(reference), right, y(reference), '#ff9da2');
    ctx.setLineDash([]);
  }
  series.forEach((samples, variant) => {
    let connected = false;
    ctx.beginPath();
    ctx.strokeStyle = colors[variant];
    samples.forEach((value, i) => {
      if (value === null) {
        connected = false;
        return;
      }
      if (connected) ctx.lineTo(x(i), y(value));
      else ctx.moveTo(x(i), y(value));
      connected = true;
    });
    ctx.stroke();
    if (samples[index] !== null) {
      ctx.fillStyle = colors[variant];
      ctx.beginPath();
      ctx.arc(x(index), y(samples[index]), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
  line(x(index), top, x(index), bottom, '#99a9b680');
}


function initialize(data) {
  const frames=data.frames, slot=byId('slot');
  slot.max=frames.length-1;
  byId('region-view').replaceChildren(...data.regions.map((r,i)=>new Option(r.name,i)));
  byId('assumptions').replaceChildren(...data.assumptions.map(text=>{
    const p=document.createElement('p');p.textContent=text;return p;
  }));
  const receiver=globalThis.feederReplay.receiver;
  const globe=createFeederGlobe(globalThis.globeReplay,receiver);
  const total=(values)=>values.reduce((a,b)=>a+b,0);
  const weighted=100*total(frames.map(f=>total(f.delivered)))/total(frames.map(f=>total(f.offered)));
  const satisfaction=data.regions.map((_,r)=>frames.map(f=>f.offered[r]?100*f.delivered[r]/f.offered[r]:100));
  satisfaction.push(frames.map(f=>100*total(f.delivered)/total(f.offered)));
  function quantile(values,q) {
    const ordered=[...values].sort((a,b)=>a-b),position=(ordered.length-1)*q,lo=Math.floor(position);
    return ordered[lo]+(ordered[Math.ceil(position)]-ordered[lo])*(position-lo);
  }
  const loads=[.5,.9,1].map(q=>frames.map(f=>quantile(f.satellites.map(s=>s.demand_gbps),q)));
  const renderCells=createCellTrafficViews(data);
  const offered=data.regions.map((_,r)=>frames.map(f=>f.offered[r]));
  function render(){
    const index=Number(slot.value), frame=frames[index];
    globe(index);
    renderCells(index);
    byId('time').textContent='时隙 '+(index+1)+' / '+frames.length+' · '+frame.timestamp+' · +'+index*10+' s';
    const cards=[
      ['区域 / 小区','4 / '+data.cell_count],
      ['总需求',total(frame.offered).toFixed(2)+' Gbps'],
      ['实际交付',total(frame.delivered).toFixed(2)+' Gbps'],
      ['当前 / 两小时加权满足率',(100*total(frame.delivered)/total(frame.offered)).toFixed(2)+'% / '+weighted.toFixed(2)+'%']
    ];
    byId('stats').replaceChildren(...cards.map(([label,value])=>{
      const div=document.createElement('div'),strong=document.createElement('strong');
      div.textContent=label;strong.textContent=value;div.append(strong);return div;
    }));
    byId('regions').replaceChildren(...data.regions.map((region,r)=>{
      const tr=document.createElement('tr');
      for(const value of [region.name,frame.offered[r].toFixed(2),frame.admitted[r].toFixed(2),frame.delivered[r].toFixed(2),satisfaction[r][index].toFixed(1)+'%']){
        const td=document.createElement('td');td.textContent=value;tr.append(td);
      }return tr;
    }));
    byId('shortfall').textContent='接入未分配 '+frame.access_unserved_gbps.toFixed(2)+' Gbps · 馈电交付缺口 '+frame.feeder_unserved_gbps.toFixed(2)+' Gbps';
    byId('satellite-count').textContent=frame.satellites.length+' 颗承载业务卫星 · '+frame.active_links+' 条全网馈电';
    byId('satellites').replaceChildren(...[...frame.satellites].sort((a,b)=>b.demand_gbps-a.demand_gbps).map(s=>{
      const tr=document.createElement('tr');
      for(const value of [s.id,s.demand_gbps.toFixed(3),s.capacity_gbps.toFixed(3),s.delivered_gbps.toFixed(3)]){
        const td=document.createElement('td');td.textContent=value;tr.append(td);
      }return tr;
    }));
    chart(byId('load'),loads,index,10,'单星负载 Gbps',5);
    const burstNames=frame.burst_areas.map(id=>data.regions.find(r=>r.id===id).name);
    byId('load-summary').textContent='当前 P50 '+loads[0][index].toFixed(3)+' Gbps · P90 '+loads[1][index].toFixed(3)+
      ' Gbps · 最大 '+loads[2][index].toFixed(3)+' Gbps · '+(burstNames.length?'突发区域 '+burstNames.join('、'):'正常时段');
    chart(byId('demand'),offered,index,10,'区域需求 Gbps');
    chart(byId('satisfaction'),satisfaction,index,10,'业务满足率 %');
  }
  let timer;
  byId('play').onclick=()=>{
    if(timer){clearInterval(timer);timer=null;byId('play').textContent='播放';return;}
    if(slot.value===slot.max)slot.value=0;
    byId('play').textContent='暂停';
    timer=setInterval(()=>{
      slot.value=Number(slot.value)+1;render();
      if(slot.value===slot.max){clearInterval(timer);timer=null;byId('play').textContent='播放';}
    },200);
  };
  slot.oninput=render;
  addEventListener('resize',render);
  render();
  byId('status').textContent='';
}
try{initialize(globalThis.trafficReplay);}catch(error){byId('status').textContent='加载失败 '+error.message;}
