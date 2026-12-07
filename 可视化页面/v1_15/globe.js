'use strict';

function createFeederGlobe(data, receiver) {
  const canvas = document.getElementById('globe');
  const context = canvas.getContext('2d');
  const earthRadius = 6378137;
  const surface = document.createElement('canvas');
  const surfaceContext = surface.getContext('2d');
  let texture = null, textureWidth = 0, textureHeight = 0, surfaceView = '';
  const textureImage = new Image();
  textureImage.onload = () => {
    const source = document.createElement('canvas');
    source.width = textureImage.width;
    source.height = textureImage.height;
    const sourceContext = source.getContext('2d', {willReadFrequently:true});
    sourceContext.drawImage(textureImage, 0, 0);
    textureWidth = source.width;
    textureHeight = source.height;
    texture = sourceContext.getImageData(0, 0, source.width, source.height).data;
    draw();
  };
  textureImage.src = globalThis.earthTextureUrl;

  function paintSurface(cx, cy, radius) {
    if (!texture) return;
    const size = Math.min(900, Math.max(256, Math.round(radius * 2)));
    const key = [size, longitude, latitude].join('/');
    if (surfaceView !== key) {
      surface.width = size;
      surface.height = size;
      const pixels = surfaceContext.createImageData(size, size);
      const sinLon = Math.sin(longitude), cosLon = Math.cos(longitude);
      const sinLat = Math.sin(latitude), cosLat = Math.cos(latitude);
      for (let y = 0; y < size; y++) {
        const north = 1 - 2 * (y + .5) / size;
        for (let x = 0; x < size; x++) {
          const east = 2 * (x + .5) / size - 1;
          const squared = east * east + north * north;
          if (squared > 1) continue;
          const depth = Math.sqrt(1 - squared);
          const px = -sinLon * east - sinLat * cosLon * north + cosLat * cosLon * depth;
          const py = cosLon * east - sinLat * sinLon * north + cosLat * sinLon * depth;
          const pz = cosLat * north + sinLat * depth;
          const u = Math.min(textureWidth - 1, Math.floor((Math.atan2(py, px) / (2 * Math.PI) + .5) * textureWidth));
          const v = Math.min(textureHeight - 1, Math.max(0, Math.floor((.5 - Math.asin(Math.max(-1, Math.min(1,pz))) / Math.PI) * textureHeight)));
          const source = (v * textureWidth + u) * 4, target = (y * size + x) * 4;
          const light = .83 + .17 * depth;
          const oceanPixel = texture[source+2] > texture[source] * 1.2 && texture[source+2] > texture[source+1] * 1.08;
          for (let c = 0; c < 3; c++) {
            const natural = 255 * Math.pow(texture[source+c] / 255, .78);
            const oceanTint = [25, 112, 205][c];
            pixels.data[target+c] = Math.min(255, (oceanPixel ? natural * .45 + oceanTint * .55 : natural) * light + 6);
          }
          pixels.data[target+3] = Math.min(255, (1 - Math.sqrt(squared)) * size * 255);
        }
      }
      surfaceContext.putImageData(pixels, 0, 0);
      surfaceView = key;
    }
    context.drawImage(surface, cx-radius, cy-radius, radius*2, radius*2);
  }

  let longitude = -110 * Math.PI / 180, latitude = 26 * Math.PI / 180;
  let zoom = 1, frameIndex = 0, drag = null, projectedStations = [];
  const toggles = ['satellites', 'gateways', 'links', 'gso'];
  const enabled = Object.fromEntries(toggles.map(key => [key, true]));
  function xyz(lon, lat) {
    const a = lon * Math.PI / 180, b = lat * Math.PI / 180;
    return [Math.cos(b)*Math.cos(a), Math.cos(b)*Math.sin(a), Math.sin(b)];
  }
  const stations = data.gateways.map(station => xyz(station.lon, station.lat));
  const protectedStation = xyz(receiver.longitude, receiver.latitude);
  function draw() {
    const width = canvas.clientWidth, height = canvas.clientHeight, ratio = devicePixelRatio || 1;
    if (!width || !height) return;
    canvas.width = width*ratio;
    canvas.height = height*ratio;
    context.scale(ratio, ratio);
    const radius = Math.min(width*.43, height*.41)*zoom;
    const cx = width/2, cy = height/2;
    const sinLon = Math.sin(longitude), cosLon = Math.cos(longitude);
    const sinLat = Math.sin(latitude), cosLat = Math.cos(latitude);
    function project(point) {
      const east = -sinLon*point[0]+cosLon*point[1];
      const north = -sinLat*cosLon*point[0]-sinLat*sinLon*point[1]+cosLat*point[2];
      const depth = cosLat*cosLon*point[0]+cosLat*sinLon*point[1]+sinLat*point[2];
      return [cx+radius*east, cy-radius*north, depth, east*east+north*north];
    }
    function visible(point) { return point[2] >= 0 || point[3] > 1.008; }
    function path(points, color, strokeWidth=1) {
      context.beginPath();
      let started = false;
      for (const point of points) {
        const p = project(point);
        if (!visible(p)) { started = false; continue; }
        if (started) context.lineTo(p[0], p[1]);
        else context.moveTo(p[0], p[1]);
        started = true;
      }
      context.strokeStyle = color;
      context.lineWidth = strokeWidth;
      context.stroke();
    }
    function dot(point, color, size, label) {
      const p = project(point);
      if (!visible(p)) return;
      context.fillStyle = color;
      context.beginPath();
      context.arc(p[0], p[1], size, 0, Math.PI*2);
      context.fill();
      if (label) {
        context.font = '12px system-ui';
        context.fillText(label, p[0]+8, p[1]-8);
      }
    }
    const background = context.createRadialGradient(cx,cy,10,cx,cy,Math.max(width,height)*.65);
    background.addColorStop(0,'#0a1826'); background.addColorStop(1,'#030a12');
    context.fillStyle = background;
    context.fillRect(0,0,width,height);
    context.fillStyle = '#779aad66';
    for (let i=0;i<130;i++) context.fillRect((i*199.7)%width,(i*73.13)%height,1,1);
    const halo = context.createRadialGradient(cx,cy,radius*.95,cx,cy,radius*1.10);
    halo.addColorStop(0,'#47ceff55'); halo.addColorStop(1,'#36b8ff00');
    context.fillStyle=halo;
    context.beginPath(); context.arc(cx,cy,radius*1.1,0,Math.PI*2); context.fill();
    const ocean=context.createRadialGradient(cx-radius*.35,cy-radius*.35,0,cx,cy,radius);
    ocean.addColorStop(0,'#286383'); ocean.addColorStop(.8,'#19435e'); ocean.addColorStop(1,'#13364d');
    context.fillStyle=ocean;
    context.beginPath(); context.arc(cx,cy,radius,0,Math.PI*2); context.fill();
    paintSurface(cx, cy, radius);
    // Each surface segment is clipped by the visible hemisphere.
    for (let lat=-60;lat<=60;lat+=30) {
      path(Array.from({length:181},(_,i)=>xyz(i*2-180,lat)),'#c2e7fa16');
    }
    for (let lon=-180;lon<180;lon+=30) {
      path(Array.from({length:91},(_,i)=>xyz(lon,i*2-90)),'#c2e7fa16');
    }
    if (!texture) for (const feature of data.land.features) {
      const geometry=feature.geometry;
      const polygons=geometry.type==='MultiPolygon'?geometry.coordinates:[geometry.coordinates];
      for (const polygon of polygons) for (const ring of polygon) {
        path(ring.map(([lon,lat])=>xyz(lon,lat)),'#6bc3b1aa',1.1);
      }
    }
    const traffic = globalThis.trafficReplay;
    traffic.regions.forEach((region, index) => {
      const color = ['#ffbd69','#ae9aff','#ff82b2','#59d9ff'][index];
      const boundary = [];
      for (let i=0;i<=12;i++) boundary.push(xyz(region.west+(region.east-region.west)*i/12,region.south));
      for (let i=0;i<=12;i++) boundary.push(xyz(region.east,region.south+(region.north-region.south)*i/12));
      for (let i=0;i<=12;i++) boundary.push(xyz(region.east-(region.east-region.west)*i/12,region.north));
      for (let i=0;i<=12;i++) boundary.push(xyz(region.west,region.north-(region.north-region.south)*i/12));
      path(boundary,color,2);
      for (let grid=1;grid<4;grid++) {
        const lon=region.west+(region.east-region.west)*grid/4;
        const lat=region.south+(region.north-region.south)*grid/4;
        path([xyz(lon,region.south),xyz(lon,region.north)],color+'88',.7);
        path([xyz(region.west,lat),xyz(region.east,lat)],color+'88',.7);
      }
      dot(xyz(region.lon,region.lat),color,6,region.name+' '+traffic.frames[frameIndex].offered[index].toFixed(2)+' Gbps');
    });
    for (const satellite of traffic.frames[frameIndex].satellites) {
      dot(satellite.position,'#ffffff',3);
      for (const area of satellite.areas) {
        const region=traffic.regions[area];
        if(project(xyz(region.lon,region.lat))[2]>0) path([xyz(region.lon,region.lat),satellite.position],'#ffe6b655',1);
      }
    }
    const frame=data.frames[frameIndex];
    if (enabled.links) for (const [gateway,...satellite] of frame.links) {
      const a=project(stations[gateway]), b=project(satellite);
      if (a[2] <= 0) continue;
      path([stations[gateway],satellite],'#4bdaae35',.7);
    }
    if (enabled.gateways) {
      projectedStations=[];
      stations.forEach((point,i)=>{
        dot(point,'#ffc86a',2.4);
        const p=project(point);
        if (p[2]>0) projectedStations.push({x:p[0],y:p[1],index:i});
      });
    } else projectedStations=[];
    if (enabled.satellites) for (const [, ...satellite] of frame.links) dot(satellite,'#60efc4',1.9);
    if (enabled.gso) {
      // GSO altitude stays at physical scale and can extend beyond the viewport.
      path([protectedStation,frame.gso],'#eeabed99',1.5);
      dot(protectedStation,'#eeabed',4,'GSO 接收站');
      const p=project(frame.gso);
      if (visible(p) && p[0]>0 && p[0]<width && p[1]>0 && p[1]<height) {
        dot(frame.gso,'#eeabed',5,'GSO');
      } else {
        const angle=Math.atan2(p[1]-cy,p[0]-cx);
        const limit=Math.min(width*.43/Math.max(Math.abs(Math.cos(angle)),.01),height*.42/Math.max(Math.abs(Math.sin(angle)),.01));
        context.fillStyle='#eeabed';
        context.font='12px system-ui';
        context.textAlign='center';
        context.fillText('↗ GSO · 高度 '+Math.round((Math.hypot(...frame.gso)-1)*earthRadius/1000)+' km',cx+Math.cos(angle)*limit,cy+Math.sin(angle)*limit);
        context.textAlign='left';
      }
    }
    document.getElementById('globe-summary').textContent = frame.links.length+' 颗活动 Starlink · '+data.gateways.length+' 座网关 · 1 条 GSO 保护链路';
  }
  canvas.addEventListener('pointerdown', event=>{
    drag=[event.clientX,event.clientY,longitude,latitude];
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove',event=>{
    if (drag) {
      longitude=drag[2]-(event.clientX-drag[0])*.006;
      latitude=Math.max(-1.45,Math.min(1.45,drag[3]+(event.clientY-drag[1])*.006));
      draw();
      return;
    }
    const box=canvas.getBoundingClientRect();
    const found=projectedStations.find(p=>Math.hypot(p.x-event.clientX+box.left,p.y-event.clientY+box.top)<7);
    canvas.title=found?data.gateways[found.index].name+' · '+data.gateways[found.index].id:'拖动旋转 · 滚轮缩放';
  });
  canvas.addEventListener('pointerup',()=>{drag=null;});
  canvas.addEventListener('pointercancel',()=>{drag=null;});
  canvas.addEventListener('wheel',event=>{
    event.preventDefault();
    zoom=Math.max(.4,Math.min(2.3,zoom*Math.exp(-event.deltaY*.001)));
    draw();
  },{passive:false});
  for (const key of toggles) document.getElementById('show-'+key).addEventListener('change',event=>{
    enabled[key]=event.target.checked;
    draw();
  });
  document.getElementById('reset-view').addEventListener('click',()=>{
    longitude=-110*Math.PI/180;latitude=26*Math.PI/180;zoom=1;draw();
  });
  document.getElementById('region-view').addEventListener('change',event=>{
    const region=globalThis.trafficReplay.regions[Number(event.target.value)];
    longitude=region.lon*Math.PI/180;latitude=region.lat*Math.PI/180;draw();
  });
  const resizeObserver = new ResizeObserver(draw);
  resizeObserver.observe(canvas.parentElement);
  addEventListener('resize',draw);
  return index=>{frameIndex=index;draw();};
}
