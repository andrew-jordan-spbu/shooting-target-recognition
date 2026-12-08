/* Demo mode (/demo): prepared photos one by one, holes revealed in turn, big running score.
   Keys: space — pause, ← → — previous / next, F — full screen. */

const cfg = window.DEMO;
const canvas = document.getElementById('demo-canvas');
const ctx = canvas.getContext('2d');
const scoreEl = document.getElementById('demo-score');
const lastEl = document.getElementById('demo-last');
const shotsEl = document.getElementById('demo-shots');
const metaEl = document.getElementById('demo-meta');

const RULE_LABEL = { touch: 'по касанию (ISSF)', center: 'по центру пробоины' };
const REVEAL_MS = 900;

let names = [];
let idx = 0;
let paused = false;
let timer = null;
let token = 0;           // cancels an older photo's reveal when the user skips
let revealDone = false;  // current photo fully shown → unpausing moves to the next one
const cache = {};        // name → {data, img}

const fmt = (v, d = 2) => Number(v).toFixed(d).replace('.', ',');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function load(name) {
  if (cache[name]) return cache[name];
  const r = await fetch('/demo/photo/' + encodeURIComponent(name) + '?model=' + encodeURIComponent(cfg.model));
  const data = await r.json();
  if (!r.ok || data.error) throw new Error(data.error || r.statusText);
  const img = new Image();
  await new Promise(ok => { img.onload = ok; img.onerror = ok; img.src = data.preview.src; });
  cache[name] = { data, img };
  return cache[name];
}

function draw(entry, holes) {
  const { data, img } = entry;
  const s = data.preview.scale;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  ctx.drawImage(img, 0, 0);
  const lw = Math.max(1.5, canvas.width / 420);
  ctx.lineWidth = lw * 0.8;
  for (const z of data.calibration.zones) {
    ctx.strokeStyle = z.score >= 7 ? '#22c55e' : '#f59e0b';
    ctx.globalAlpha = 0.85;
    ctx.beginPath();
    if (z.rx !== undefined) ctx.ellipse(z.cx * s, z.cy * s, z.rx * s, z.ry * s, (z.angle || 0) * Math.PI / 180, 0, 2 * Math.PI);
    else ctx.arc(z.cx * s, z.cy * s, z.radius * s, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.font = `bold ${Math.round(lw * 9)}px sans-serif`;
  holes.forEach((h, i) => {
    const [x1, y1, x2, y2] = h.box.map(v => v * s);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2, r = Math.max(x2 - x1, y2 - y1) / 2 + lw * 2;
    const fresh = i === holes.length - 1;
    ctx.strokeStyle = fresh ? '#38bdf8' : '#e8eaf0';
    ctx.lineWidth = fresh ? lw * 1.8 : lw;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(String(h[cfg.rule]), cx + r + 2, cy - r / 2);
  });
}

function meta(entry, extra = '') {
  const d = entry ? entry.data : null;
  const dots = names.map((_, i) => `<i class="${i === idx ? 'on' : ''}"></i>`).join('');
  metaEl.innerHTML = `${d ? `${esc(d.name)} · калибровка: ${esc(d.calibration.method_label)}<br>` : ''}
    Модель ${d && Object.values(d.models)[0] ? esc(Object.values(d.models)[0].label) : '—'},
    порог ${fmt(cfg.conf)}, подсчёт ${RULE_LABEL[cfg.rule]}
    ${paused ? '<br><span class="paused">Пауза — пробел, чтобы продолжить</span>' : ''}${extra}
    <div class="dots">${dots}</div>`;
}

async function show(i) {
  clearTimeout(timer);
  const my = ++token;
  idx = (i + names.length) % names.length;
  const name = names[idx];
  let entry;
  try {
    entry = await load(name);
  } catch (err) {
    meta(null, `<br><span class="paused">${esc(name)}: ${esc(err.message)}</span>`);
    if (!paused) timer = setTimeout(() => show(idx + 1), 2000);
    return;
  }
  if (my !== token) return;
  load(names[(idx + 1) % names.length]).catch(() => {});   // prefetch

  const model = Object.values(entry.data.models)[0];
  const holes = model ? model.holes.filter(h => h.conf >= cfg.conf).sort((a, b) => b.conf - a.conf) : [];
  scoreEl.innerHTML = `0<small> / ${holes.length * 10}</small>`;
  lastEl.textContent = '';
  shotsEl.innerHTML = '';
  meta(entry);
  draw(entry, []);

  revealDone = false;
  let sum = 0;
  for (let k = 0; k < holes.length; k++) {
    await sleep(k === 0 ? 600 : REVEAL_MS);
    while (paused && my === token) await sleep(150);
    if (my !== token) return;
    const h = holes[k], pts = h[cfg.rule];
    sum += pts;
    draw(entry, holes.slice(0, k + 1));
    scoreEl.innerHTML = `${sum}<small> / ${holes.length * 10}</small>`;
    lastEl.innerHTML = `№${k + 1}: <b>${pts}</b>`;
    shotsEl.insertAdjacentHTML('beforeend', `<span class="shot${pts >= 9 ? ' hi' : ''}">${pts}</span>`);
  }
  if (!holes.length) lastEl.textContent = 'пробоин нет';
  revealDone = true;
  if (!paused && my === token) timer = setTimeout(() => show(idx + 1), cfg.interval * 1000);
}

document.addEventListener('keydown', e => {
  if (e.key === ' ') {
    e.preventDefault();
    paused = !paused;
    if (paused) { clearTimeout(timer); meta(cache[names[idx]]); }
    else { meta(cache[names[idx]]); if (revealDone) show(idx + 1); }
  } else if (e.key === 'ArrowRight') show(idx + 1);
  else if (e.key === 'ArrowLeft') show(idx - 1);
  else if (e.key === 'f' || e.key === 'F' || e.key === 'а' || e.key === 'А') {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(() => {});
  }
});

(async () => {
  const r = await fetch('/demo/list');
  const d = await r.json();
  names = d.photos;
  if (!names.length) {
    document.getElementById('demo').innerHTML = `<div class="empty">
      <h2>Нет фото для демо</h2>
      <p>Положите снимки мишеней (.jpg, .png) в папку<br><code>${esc(d.dir)}</code></p>
      <p>и обновите страницу. Камера и сеть не нужны.</p></div>`;
    return;
  }
  show(0);
})();
