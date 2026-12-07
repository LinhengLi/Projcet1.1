"""Self-contained browser report generated after evaluation."""
import json


def write_report(destination, rows, summary):
    payload = json.dumps(dict(rows=rows, summary=summary), ensure_ascii=False).replace("<", "\u003c")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V1.18 评估结果</title>
<style>body{background:#08131f;color:#deebf2;font:15px system-ui;margin:30px auto;max-width:1200px;padding:20px}canvas{width:100%;height:280px;background:#102738;margin:10px 0}p{line-height:1.8}pre{white-space:pre-wrap}span{margin-right:20px}</style>
<h1>V1.18 GNN 馈电资源分配</h1><p id="scope"></p>
<p><span style="color:#f5b568">● 原始分频</span><span style="color:#a797ff">● CTS</span><span style="color:#64dbc1">● 本次方案</span></p>
<h2>馈电 I/N 失效率</h2><canvas id="failure"></canvas><h2>业务满足率</h2><canvas id="service"></canvas>
<h2>固定分母不可用率</h2><canvas id="unavailable"></canvas><h2>EPFD 瞬时参考上限比值</h2><canvas id="epfd"></canvas>
<pre id="summary"></pre><script>const data=PAYLOAD;
document.getElementById('scope').textContent=data.summary.diagnostic_training_overlap?'诊断回放，包含训练或验证时段。':'本次时段与模型记录的训练和验证集合分离。';
document.getElementById('summary').textContent=JSON.stringify(data.summary,null,2);
function draw(id,series,unit,reference){
const c=document.getElementById(id),w=c.clientWidth,h=280,d=devicePixelRatio||1;c.width=w*d;c.height=h*d;const x=c.getContext('2d');x.scale(d,d);
const values=series.flat().filter(v=>v!==null);const high=Math.max(...values,reference||0,0.01)*1.08;
const X=i=>58+(w-78)*i/Math.max(data.rows.length-1,1),Y=v=>h-32-(h-60)*v/high;
x.fillStyle='#abc0d0';x.font='12px system-ui';x.fillText(unit,6,15);
for(let j=0;j<=4;j++){let value=high*j/4;x.fillText(value.toFixed(2),4,Y(value)+4);x.strokeStyle='#2a4355';x.beginPath();x.moveTo(58,Y(value));x.lineTo(w-20,Y(value));x.stroke();}
const colors=series.length===1?['#64dbc1']:['#f5b568','#a797ff','#64dbc1'];
series.forEach((s,k)=>{x.strokeStyle=colors[k];x.beginPath();let begun=false;s.forEach((v,i)=>{if(v===null){begun=false;return;}if(begun)x.lineTo(X(i),Y(v));else x.moveTo(X(i),Y(v));begun=true;});x.stroke();});
if(reference!==null){x.strokeStyle='#ff9aa8';x.setLineDash([4,4]);x.beginPath();x.moveTo(58,Y(reference));x.lineTo(w-20,Y(reference));x.stroke();x.setLineDash([]);}
x.fillStyle='#abc0d0';x.fillText('起始帧 '+data.rows[0].frame,58,h-8);x.fillText('末帧 '+data.rows.at(-1).frame,w-115,h-8);
}
const total=a=>a.reduce((x,y)=>x+y,0),r=data.rows;
function render(){draw('failure',[r.map(v=>100*v.baseline_failed/v.reference_links),r.map(v=>100*v.cts_failed/v.reference_links),r.map(v=>v.failure_rate===null?null:100*v.failure_rate)],'失效率 %',null);
draw('service',[r.map(v=>100*total(v.baseline_delivered_gbps)/total(v.offered_gbps)),r.map(v=>100*total(v.cts_delivered_gbps)/total(v.offered_gbps)),r.map(v=>100*v.satisfaction)],'业务满足率 %',null);
draw('unavailable',[r.map(v=>100*v.unavailability)],'不可用率 %（包含暂停）',null);draw('epfd',[r.map(v=>v.epfd_peak_ratio)],'EPFD / 参考上限',1);}
addEventListener('resize',render);render();</script></html>"""
    (destination / "report.html").write_text(page.replace("PAYLOAD", payload), encoding="utf-8")
