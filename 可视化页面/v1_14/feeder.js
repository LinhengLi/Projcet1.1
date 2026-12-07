'use strict';

const byId = id => document.getElementById(id);
const percent = value => value.toFixed(3) + '%';
const displayDb = value => value === null ? '零贡献' : value.toFixed(2);
const colors = ['#64dbc1'];
const windowName = window => (window.center_hz / 1e9).toFixed(2) + ' GHz · ' +
  (window.kind === 'carrier_center' ? '中心' : '边界');

function fillTable(id, rows, reference) {
  byId(id).replaceChildren(...rows.map(([label, ...values]) => {
    const row = document.createElement('tr');
    row.insertCell().textContent = label;
    for (const value of values) {
      const cell = row.insertCell();
      cell.textContent = reference === undefined ? value : displayDb(value);
      if (reference !== undefined && value !== null && value > reference) cell.className = 'over';
    }
    return row;
  }));
}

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

function init(data) {
  const {frames, model, receiver, step_seconds: step} = data;
  const slot = byId('slot'), band = byId('band'), diameter = byId('diameter'), selected = byId('window');
  slot.max = frames.length - 1;
  diameter.replaceChildren(...model.diameters_m.map((m, i) => new Option(m, i)));
  byId('scenario').textContent += ' · ' + data.gateway_count + ' 座网关 · ' + data.satellite_count +
    ' 条轨道记录 · 最低仰角 40° · 网关按编号轮询，站内最大仰角优先 · 每站 8 副接收天线、8 × 100 MHz · 单星最多 1 站、1 信道';
  byId('receiver').textContent = receiver.name + '（' + receiver.id + '） · 指向 ' +
    receiver.research_metadata.pointing_satellite_id;
  const sumActive = frames.reduce((total, frame) => total + frame.active, 0);
  const lf = frames.map(frame => frame.baseline.failed / frame.active * 100);
  const weighted = percent(
    frames.reduce((total, frame) => total + frame.baseline.failed, 0) / sumActive * 100);
  const renderGlobe = createFeederGlobe(globalThis.globeReplay, receiver);
  let available = [];
  function updateWindows() {
    available = model.windows.map((window, i) => ({window, i}))
      .filter(({window}) => window.bandwidth_hz === Number(band.value));
    selected.replaceChildren(...available.map(({window, i}) => new Option(windowName(window), i)));
  }
  function render() {
    const i = Number(slot.value), row = frames[i], d = Number(diameter.value), w = Number(selected.value);
    renderGlobe(i);
    const reference = band.value === '40000' ? -164 : -150;
    byId('time').textContent = '时隙 ' + (i + 1) + ' / ' + frames.length + ' · +' + i * step +
      ' s · ' + new Date(row.timestamp).toISOString().slice(0, 19).replace('T', ' ') + ' UTC';
    const cards = [
      ['活动链路 / 网关', row.active + ' / ' + row.gateways],
      ['馈电失效率', percent(lf[i]) + ' · ' + row.baseline.failed + ' 条'],
      ['两小时加权失效率', weighted],
      ['峰值 I/N', displayDb(row.baseline.peak_in_db) + ' dB']
    ];
    byId('stats').replaceChildren(...cards.map(([label, value]) => {
      const card = document.createElement('div'), number = document.createElement('strong');
      card.textContent = label;
      number.textContent = value;
      card.append(number);
      return card;
    }));
    fillTable('channels', Array.from({length: 8}, (_, c) => [
      (17.85 + 0.1 * c).toFixed(2) + ' GHz',
      row.baseline.channels[c] + ' / ' + row.baseline.failed_by_channel[c]
    ]));
    fillTable('windows', available.map(({window, i}) => [
      windowName(window), row.baseline.epfd[d][i]
    ]), reference);
    byId('epfd-now').textContent = '当前窗口 EPFD ' + displayDb(row.baseline.epfd[d][w]) + ' · 参考线 ' + reference + ' dB(W/m²)';
    chart(byId('lf'), [lf], i, step, '失效率 %');
    const epfdSeries = frames.map(frame => frame.baseline.epfd[d][w]);
    byId('epfd-exceedance').textContent = '所选窗口超参考线时隙 ' +
      epfdSeries.filter(value => value !== null && value > reference).length +
      ' / ' + frames.length;
    chart(byId('epfd'), [epfdSeries], i, step, 'dB(W/m²)', reference);
  }
  let timer;
  const play = byId('play');
  function pause() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = '播放';
  }
  play.addEventListener('click', () => {
    if (timer !== undefined) {
      pause();
      return;
    }
    if (slot.value === slot.max) slot.value = 0;
    render();
    play.textContent = '暂停';
    timer = setInterval(() => {
      slot.value = Number(slot.value) + 1;
      render();
      if (slot.value === slot.max) pause();
    }, 160);
  });
  band.addEventListener('change', () => { updateWindows(); render(); });
  for (const control of [slot, diameter, selected]) control.addEventListener('input', render);
  addEventListener('resize', render);
  updateWindows();
  byId('replay').hidden = false;
  render();
}

try {
  if (!globalThis.feederReplay) throw new Error('缺少 feeder-data.js');
  init(globalThis.feederReplay);
  byId('status').textContent = '';
} catch (error) {
  byId('status').textContent = '无法读取馈电回放数据（' + error.message + '）。';
}
