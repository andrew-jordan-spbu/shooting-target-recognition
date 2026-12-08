/* «Проверка фото» (/lab): draw calibration zones and detections, filter by a threshold
   per model on the client, compare models and score against optional YOLO labels. */

const form      = document.getElementById('lab-form');
const filesIn   = document.getElementById('lab-files');
const thrEl     = document.getElementById('lab-thr');
const statusEl  = document.getElementById('lab-status');
const runBtn    = document.getElementById('lab-run');
const summaryEl = document.getElementById('lab-summary');
const resultsEl = document.getElementById('lab-results');

const COLOR = {
  zoneBull: '#22c55e', zoneOuter: '#f59e0b',
  both: '#38bdf8', only: '#f97316', single: '#38bdf8', gt: '#ef4444',
};

let data = null;        // last /lab/analyze response
const images = {};      // photo index → loaded <img>
const LABELS = {};      // model key → label
const thr = {};         // model key → current threshold (starts at the model's default)
(window.LAB_MODELS || []).forEach(m => { LABELS[m.key] = m.label; thr[m.key] = m.conf; });

const fmt = (v, d = 1) => Number(v).toFixed(d).replace('.', ',');
const pct = v => (v === null || Number.isNaN(v)) ? '—' : fmt(100 * v, 1) + ' %';
const rule = () => document.querySelector('input[name=rule]:checked').value;
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const modeKeys = () => {
  const el = document.querySelector('input[name=mode]:checked');
  return el ? el.value.split(',') : [];
};

// One threshold slider per model of the chosen mode.
function buildSliders(keys) {
  thrEl.innerHTML = keys.map(k => `
    <label for="thr-${k}">Порог ${esc(LABELS[k] || k)}: <output id="thr-out-${k}">${fmt(thr[k], 2)}</output></label>
    <input type="range" id="thr-${k}" data-key="${k}" min="0.05" max="0.95" step="0.01" value="${thr[k]}">`).join('');
  thrEl.querySelectorAll('input[type=range]').forEach(el => el.addEventListener('input', () => {
    const k = el.dataset.key;
    thr[k] = Number(el.value);
    document.getElementById('thr-out-' + k).value = fmt(thr[k], 2);
    render();
  }));
}
buildSliders(modeKeys());

// ── Geometry ─────────────────────────────────────────────────────────────

function centre(box) { return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]; }
function halfSide(box) { return Math.max(box[2] - box[0], box[3] - box[1]) / 2; }

// Greedy one-to-one match of dets (sorted by conf) to boxes by centre distance.
// Same rule as web/lab.py::match_holes. Returns index in boxes or -1 per det.
function match(dets, boxes) {
  const used = new Set();
  return dets.map(d => {
    const [cx, cy] = centre(d.box);
    let best = -1, bd = Infinity;
    boxes.forEach((b, j) => {
      if (used.has(j)) return;
      const [bx, by] = centre(b);
      const dist = Math.hypot(cx - bx, cy - by);
      if (dist <= Math.max(halfSide(d.box), halfSide(b), 3) && dist < bd) { best = j; bd = dist; }
    });
    if (best >= 0) used.add(best);
    return best;
  });
}

function visible(model, key) {
  return model.holes.filter(h => h.conf >= thr[key]).sort((a, b) => b.conf - a.conf);
}

// ── Per-photo analysis for the current threshold and rule ────────────────

function modelKeys(photo) {
  return (data.order || Object.keys(photo.models)).filter(k => k in photo.models);
}

function analyse(photo) {
  const keys = modelKeys(photo);
  const out = {};
  keys.forEach(k => {
    const dets = visible(photo.models[k], k);
    const sum = dets.reduce((s, h) => s + h[rule()], 0);
    let tp = null;
    if (photo.gt) tp = match(dets, photo.gt).filter(j => j >= 0).length;
    out[k] = { dets, sum, tp, only: new Set() };
  });
  // "only this model": not matched by any other compared model
  if (keys.length >= 2) {
    keys.forEach(a => {
      const seen = new Set();
      keys.filter(b => b !== a).forEach(b => {
        match(out[a].dets, out[b].dets.map(h => h.box)).forEach((j, i) => { if (j >= 0) seen.add(i); });
      });
      out[a].dets.forEach((_, i) => { if (!seen.has(i)) out[a].only.add(i); });
    });
  }
  return out;
}

// ── Drawing ──────────────────────────────────────────────────────────────

function drawPhoto(canvas, photo, res, compare) {
  const img = images[photo._idx];
  const s = photo.preview.scale;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const lw = Math.max(1.5, canvas.width / 500);

  // zones (original pixel coordinates → preview)
  ctx.lineWidth = lw * 0.8;
  for (const z of photo.calibration.zones) {
    ctx.strokeStyle = z.score >= 7 ? COLOR.zoneBull : COLOR.zoneOuter;
    ctx.beginPath();
    if (z.rx !== undefined) {
      ctx.ellipse(z.cx * s, z.cy * s, z.rx * s, z.ry * s, (z.angle || 0) * Math.PI / 180, 0, 2 * Math.PI);
    } else {
      ctx.arc(z.cx * s, z.cy * s, z.radius * s, 0, 2 * Math.PI);
    }
    ctx.stroke();
  }

  // ground truth
  if (photo.gt) {
    ctx.strokeStyle = COLOR.gt;
    ctx.lineWidth = lw;
    for (const b of photo.gt) {
      const [cx, cy] = centre(b);
      ctx.beginPath();
      ctx.arc(cx * s, cy * s, (halfSide(b) + 4) * s, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }

  // detections
  ctx.font = `bold ${Math.round(lw * 7)}px sans-serif`;
  res.dets.forEach((h, i) => {
    const color = compare ? (res.only.has(i) ? COLOR.only : COLOR.both) : COLOR.single;
    const [x1, y1, x2, y2] = h.box.map(v => v * s);
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = color;
    ctx.fillText(String(h[rule()]), x2 + 2, y1 + lw * 6);
  });
}

// ── Rendering ────────────────────────────────────────────────────────────

function render() {
  if (!data) return;
  const photos = data.photos.filter(p => !p.error);
  const keys = photos.length ? modelKeys(photos[0]) : [];
  const compare = keys.length >= 2;
  const results = photos.map(analyse);

  // summary
  const rows = keys.map(k => {
    let n = 0, sum = 0, tp = 0, nGt = 0, nDetGt = 0, withGt = false;
    const times = [];
    photos.forEach((p, i) => {
      const r = results[i][k];
      n += r.dets.length; sum += r.sum; times.push(p.models[k].ms);
      if (p.gt) { withGt = true; tp += r.tp; nGt += p.gt.length; nDetGt += r.dets.length; }
    });
    times.sort((a, b) => a - b);
    const med = times.length ? times[Math.floor(times.length / 2)] : 0;
    const P = withGt && nDetGt ? tp / nDetGt : null, R = withGt && nGt ? tp / nGt : null;
    const F = P !== null && R !== null && P + R > 0 ? 2 * P * R / (P + R) : null;
    const only = compare ? photos.reduce((s, _, i) => s + results[i][k].only.size, 0) : null;
    return `<tr><td>${esc(photos[0].models[k].label)}</td><td>${fmt(thr[k], 2)}</td><td>${n}</td><td>${sum}</td>
      ${compare ? `<td>${only}</td>` : ''}
      <td>${fmt(med)}</td><td>${pct(P)}</td><td>${pct(R)}</td><td>${pct(F)}</td></tr>`;
  }).join('');
  const calibMs = photos.map(p => p.calibration.ms).sort((a, b) => a - b);
  const methods = {};
  photos.forEach(p => { methods[p.calibration.method_label] = (methods[p.calibration.method_label] || 0) + 1; });
  summaryEl.classList.remove('hidden');
  summaryEl.innerHTML = `
    <h3>Сводка: ${photos.length} фото, подсчёт ${rule() === 'touch' ? 'по касанию' : 'по центру'}</h3>
    <table class="lab-table">
      <tr><th>Модель</th><th>Порог</th><th>Пробоин</th><th>Сумма очков</th>${compare ? '<th>Только эта модель</th>' : ''}
          <th>Медиана, мс</th><th>Точность</th><th>Полнота</th><th>F1</th></tr>
      ${rows}
    </table>
    <p class="lab-meta">Калибровка: ${Object.entries(methods).map(([m, c]) => `${esc(m)} — ${c}`).join('; ')};
      медиана ${fmt(calibMs[Math.floor(calibMs.length / 2)] || 0)} мс.
      Точность и полнота — только по фото с разметкой; время первого фото включает загрузку модели.</p>
    <div class="lab-legend">
      <span><i style="background:${COLOR.zoneBull}"></i>зоны 7–10</span>
      <span><i style="background:${COLOR.zoneOuter}"></i>зоны 1–6</span>
      ${compare ? `<span><i style="background:${COLOR.both}"></i>нашла и другая модель</span>
                   <span><i style="background:${COLOR.only}"></i>нашла только эта модель</span>`
                : `<span><i style="background:${COLOR.single}"></i>пробоина</span>`}
      <span><i style="background:${COLOR.gt}"></i>разметка</span>
    </div>`;

  // per photo
  resultsEl.innerHTML = '';
  data.photos.forEach((p, idx) => {
    const card = document.createElement('div');
    card.className = 'lab-panel';
    if (p.error) {
      card.innerHTML = `<h3>${esc(p.name)}</h3><p class="lab-error">${esc(p.error)}</p>`;
      resultsEl.appendChild(card);
      return;
    }
    const res = results[photos.indexOf(p)];
    const c = p.calibration;
    card.innerHTML = `<h3>${esc(p.name)}</h3>
      <p class="lab-meta">${p.width}×${p.height} · калибровка: <b>${esc(c.method_label)}</b>, ${fmt(c.ms)} мс
      ${c.method === 'rings' ? ' · <span class="warn">яблоко не найдено — результат ненадёжен</span>' : ''}
      ${p.gt ? ` · в разметке ${p.gt.length} пробоин` : ''}</p>
      <div class="lab-row"></div>`;
    const row = card.querySelector('.lab-row');
    modelKeys(p).forEach(k => {
      const m = p.models[k], r = res[k];
      const col = document.createElement('div');
      col.className = 'lab-col';
      const prec = p.gt && r.dets.length ? r.tp / r.dets.length : null;
      const rec = p.gt && p.gt.length ? r.tp / p.gt.length : null;
      col.innerHTML = `<canvas></canvas>
        <p class="lab-meta"><b>${esc(m.label)}</b>: ${r.dets.length} пробоин, сумма <b>${r.sum}</b>, ${fmt(m.ms)} мс
        ${compare ? ` · <span class="lab-only">только эта: ${r.only.size}</span>` : ''}
        ${p.gt ? ` · точность ${pct(prec)}, полнота ${pct(rec)}` : ''}</p>
        <details class="lab-holes"><summary>Пробоины</summary>
          <table class="lab-table"><tr><th>№</th><th>Уверенность</th><th>По касанию</th><th>По центру</th></tr>
          ${r.dets.map((h, i) => `<tr${r.only.has(i) ? ' class="lab-only"' : ''}><td>${i + 1}</td>
            <td>${fmt(h.conf, 2)}</td><td>${h.touch}</td><td>${h.center}</td></tr>`).join('')}
          </table></details>`;
      row.appendChild(col);
      drawPhoto(col.querySelector('canvas'), p, r, compare);
    });
    resultsEl.appendChild(card);
  });
}

// ── Events ───────────────────────────────────────────────────────────────

// Sliders follow the shown results; before the first run they follow the chosen mode.
document.querySelectorAll('input[name=mode]').forEach(el => el.addEventListener('change', () => {
  if (!data) buildSliders(modeKeys());
}));
document.querySelectorAll('input[name=rule]').forEach(el => el.addEventListener('change', render));

form.addEventListener('submit', async e => {
  e.preventDefault();
  if (!filesIn.files.length) { statusEl.textContent = 'Выберите фото'; return; }
  const fd = new FormData();
  for (const f of filesIn.files) fd.append('files', f);
  fd.append('models', document.querySelector('input[name=mode]:checked').value);
  runBtn.disabled = true;
  statusEl.textContent = 'Обработка…';
  const t0 = performance.now();
  try {
    const r = await fetch('/lab/analyze', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    await Promise.all(d.photos.map((p, i) => new Promise(ok => {
      p._idx = i;
      if (p.error) return ok();
      const img = new Image();
      img.onload = ok; img.onerror = ok;
      img.src = p.preview.src;
      images[i] = img;
    })));
    data = d;
    buildSliders(d.order);
    statusEl.textContent = `Готово за ${fmt((performance.now() - t0) / 1000)} с`;
    render();
  } catch (err) {
    statusEl.textContent = 'Ошибка: ' + err.message;
  } finally {
    runBtn.disabled = false;
  }
});
