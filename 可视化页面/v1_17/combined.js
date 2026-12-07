'use strict';
const colors=['#f5b568','#64dbc1'];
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



function initialize(data){
  const {frames,windows,diameters_m}=data;
  globalThis.trafficReplay=data;
  const globe=createFeederGlobe(globalThis.globeReplay,data.receiver);
  const slot=byId('slot'),diameter=byId('diameter'),band=byId('band');
  slot.max=frames.length-1;
  byId('region-view').replaceChildren(...data.regions.map((r,i)=>new Option(r.name,i)));
  const sum=values=>values.reduce((a,b)=>a+b,0);
  const failure=frames.map(f=>100*f.failed/f.active);
  const satisfaction=frames.map(f=>100*sum(f.delivered)/sum(f.offered));
  const weightedFailure=100*sum(frames.map(f=>f.failed))/sum(frames.map(f=>f.active));
  const weightedSatisfaction=100*sum(frames.map(f=>sum(f.delivered)))/sum(frames.map(f=>sum(f.offered)));
  const ctsFailure=frames.map(f=>100*f.cts_failed/f.active);
  const ctsSatisfaction=frames.map(f=>100*sum(f.cts_delivered)/sum(f.offered));
  const ctsWeightedFailure=100*data.cts_summary.cts_failure_rate;
  const ctsWeightedSatisfaction=100*sum(frames.map(f=>sum(f.cts_delivered)))/sum(frames.map(f=>sum(f.offered)));
  byId('cts-summary').textContent='两小时加权馈电失效率 '+weightedFailure.toFixed(3)+'% → '+ctsWeightedFailure.toFixed(3)+
    '% · 相对降低 '+(100*data.cts_summary.relative_reduction).toFixed(2)+'% · 改善 '+data.cts_summary.improved_frames+
    ' 帧 / 变差 '+data.cts_summary.worsened_frames+' 帧';
  let peaks=[],originalPeaks=[];
  function selectEPFD(){
    const ds=diameter.value==='all'?diameters_m.map((_,i)=>i):[Number(diameter.value)];
    const ws=windows.map((w,i)=>i).filter(i=>band.value==='all'||windows[i].bandwidth_hz===Number(band.value));
    function peakSeries(key){return frames.map(f=>{
      let peak={ratio:0,db:null,diameter:ds[0],window:ws[0]};
      for(const d of ds)for(const w of ws){
        const value=f[key][d][w],limit=windows[w].bandwidth_hz===40000?-164:-150;
        const ratio=value===null?0:10**((value-limit)/10);
        if(ratio>peak.ratio)peak={ratio,db:value,diameter:d,window:w};
      }
      return peak;
    });}
    originalPeaks=peakSeries('epfd');peaks=peakSeries('cts_epfd');
    byId('epfd-count').textContent='超限时隙 原始 '+originalPeaks.filter(p=>p.ratio>1).length+' → CTS '+peaks.filter(p=>p.ratio>1).length+' / '+frames.length+' · 10 s 采样';
  }
  function render(){
    const i=Number(slot.value),f=frames[i],peak=peaks[i],window=windows[peak.window];
    globe(i);
    byId('time').textContent='时隙 '+(i+1)+' / '+frames.length+' · +'+i*10+' s · '+f.timestamp;
    byId('failure-now').textContent=failure[i].toFixed(3)+'% → '+ctsFailure[i].toFixed(3)+'%';
    byId('failure-total').textContent='当前失效 '+f.failed+' → '+f.cts_failed+' / '+f.active+' 条 · 两小时 '+weightedFailure.toFixed(3)+'% → '+ctsWeightedFailure.toFixed(3)+'%';
    byId('satisfaction-now').textContent=satisfaction[i].toFixed(2)+'% → '+ctsSatisfaction[i].toFixed(2)+'%';
    byId('satisfaction-total').textContent='两小时加权 '+weightedSatisfaction.toFixed(2)+'% → '+ctsWeightedSatisfaction.toFixed(2)+'%';
    byId('epfd-now').textContent=(peak.ratio>1?'超限 · ':'参考线内 · ')+peak.ratio.toFixed(2)+' 倍';
    byId('epfd-now').className=peak.ratio>1?'risk':'good';
    byId('epfd-condition').textContent=diameters_m[peak.diameter]+' m · '+(window.bandwidth_hz/1000)+' kHz · '+
      (window.center_hz/1e9).toFixed(2)+' GHz · '+(window.kind==='carrier_center'?'中心':'边界')+' · '+
      (peak.db===null?'零贡献':peak.db.toFixed(2)+' dB(W/m²)');
    chart(byId('failure'),[failure,ctsFailure],i,10,'失效率 %');
    chart(byId('satisfaction'),[satisfaction,ctsSatisfaction],i,10,'满足率 %');
    chart(byId('epfd'),[originalPeaks.map(p=>p.ratio),peaks.map(p=>p.ratio)],i,10,'参考上限比值',1);
  }
  let timer=null;
  byId('play').onclick=()=>{
    if(timer){clearInterval(timer);timer=null;byId('play').textContent='播放';return;}
    if(slot.value===slot.max)slot.value=0;
    byId('play').textContent='暂停';
    render();
    timer=setInterval(()=>{
      slot.value=Number(slot.value)+1;render();
      if(slot.value===slot.max){clearInterval(timer);timer=null;byId('play').textContent='播放';}
    },200);
  };
  slot.oninput=render;
  for(const select of [diameter,band])select.onchange=()=>{selectEPFD();render();};
  addEventListener('resize',render);
  selectEPFD();render();
  byId('status').textContent='';
}
try{initialize(globalThis.combinedReplay);}catch(error){byId('status').textContent='加载失败 '+error.message;}
