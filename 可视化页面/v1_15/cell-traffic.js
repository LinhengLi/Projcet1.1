'use strict';

function createCellTrafficViews(data) {
  const container=document.getElementById('cell-maps');
  const metric=document.getElementById('cell-metric');
  const detail=document.getElementById('cell-detail');
  const groups=data.regions.map(region=>{
    const section=document.createElement('section');
    section.className='cell-region';
    const title=document.createElement('h3');
    title.textContent=region.name;
    const summary=document.createElement('p');
    const orientation=document.createElement('p');
    orientation.className='cell-orientation';
    orientation.textContent='北 ↑ · 西 ← → 东';
    const grid=document.createElement('div');
    grid.className='cell-grid';
    grid.setAttribute('aria-label',region.name+'二维小区流量');
    const members=data.cells.map((cell,index)=>({cell,index}))
      .filter(({cell})=>cell.area===region.id)
      .sort((a,b)=>b.cell.south-a.cell.south || a.cell.west-b.cell.west);
    const buttons=members.map(({cell,index})=>{
      const button=document.createElement('button');
      button.className='cell-tile';
      const id=document.createElement('span');
      id.textContent=cell.id.split('_').slice(-2).join(' ');
      const value=document.createElement('strong');
      button.append(id,value);
      grid.append(button);
      return {button,value,cell,index};
    });
    section.append(title,summary,orientation,grid);
    container.append(section);
    return {summary,buttons};
  });
  // A common full-run scale makes cell colors comparable across regions and times.
  const maxima={};
  for(const key of ['cell_demand_mbps','cell_burst_mbps']) {
    maxima[key]=Math.max(1,...data.frames.map(frame=>Math.max(...frame[key])));
  }
  let frameIndex=0,selectedIndex=null;
  function showDetail(index) {
    selectedIndex=index;
    const cell=data.cells[index],frame=data.frames[frameIndex];
    const demand=frame.cell_demand_mbps[index],burst=frame.cell_burst_mbps[index];
    detail.textContent=cell.id+' · 经度 '+cell.west.toFixed(2)+'～'+cell.east.toFixed(2)+
      '° · 纬度 '+cell.south.toFixed(2)+'～'+cell.north.toFixed(2)+'° · 人口 '+Math.round(cell.population).toLocaleString()+
      ' · 正常 '+(demand-burst).toFixed(2)+' Mbps · 突发增量 '+burst.toFixed(2)+' Mbps · 总需求 '+demand.toFixed(2)+' Mbps';
  }
  function render(index) {
    frameIndex=index;
    const frame=data.frames[index],key=metric.value,max=maxima[key];
    document.getElementById('cell-scale').textContent='统一色标 0 → '+max.toFixed(1)+' Mbps · 全时段固定';
    groups.forEach(({summary,buttons},r)=>{
      summary.textContent='区域需求 '+frame.offered[r].toFixed(3)+' Gbps · 突发增量 '+
        (buttons.reduce((sum,item)=>sum+frame.cell_burst_mbps[item.index],0)/1000).toFixed(3)+' Gbps';
      for(const {button,value,cell,index:ci} of buttons) {
        const rate=frame[key][ci],fraction=Math.max(0,Math.min(1,rate/max));
        button.style.backgroundColor='hsl('+(205-175*fraction).toFixed(1)+' 65% '+(17+fraction*28).toFixed(1)+'%)';
        button.classList.toggle('burst-cell',frame.cell_burst_mbps[ci]>0);
        value.textContent=rate.toFixed(1);
        button.setAttribute('aria-label',cell.id+' '+rate.toFixed(2)+' Mbps'+(frame.cell_burst_mbps[ci]>0?'，突发中':''));
        button.title=button.getAttribute('aria-label');
      }
    });
    if(selectedIndex!==null)showDetail(selectedIndex);
  }
  for(const {buttons} of groups)for(const {button,index} of buttons) {
    button.addEventListener('mouseenter',()=>showDetail(index));
    button.addEventListener('focus',()=>showDetail(index));
    button.addEventListener('click',()=>showDetail(index));
  }
  metric.addEventListener('change',()=>render(frameIndex));
  return render;
}
