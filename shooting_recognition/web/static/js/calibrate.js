const canvas    = document.getElementById('calib-canvas');
const ctx       = canvas.getContext('2d');
const zonesList = document.getElementById('zones-list');
const hint      = document.getElementById('calib-hint');
const statusEl  = document.getElementById('detect-status');
const semiBanner = document.getElementById('semi-banner');
const semiTitle  = document.getElementById('semi-title');
const zoneDesc   = document.getElementById('zone-desc');
const methodEl   = document.getElementById('calib-method');

// ── State ─────────────────────────────────────────────────────────────────
let zones    = [];
let bgImage  = null;
let editMode = false;
let dragIdx  = -1;
let dragMode = '';

// Semi-auto state
let mode = 'auto';   // 'auto' | 'semi'
let semiScore = 10;  // next zone to collect (10 → 1)
let targetCx  = null;
let targetCy  = null;
let previewR  = 0;   // live preview radius while hovering in semi mode

// What produced the zones (sent back on confirm, shown in the report)
let autoMeta = { method: null, template: null, detect_ms: null };
let zonesEdited = false;
let autoZones = [];   // copy of the detected zones, restored when leaving semi-auto

const METHOD_LABELS = {
  black_ellipse: 'эллипс чёрного яблока, шаблон ISSF',
  rings:         'запасной метод: поиск колец',
  semi_manual:   'полуавтоматическая разметка',
};
const FITTED_RINGS_LABEL = 'эллипс чёрного яблока, кольца по линиям мишени';

// ── Mode switching ────────────────────────────────────────────────────────

function switchMode(val) {
  mode = val;
  if (mode === 'semi') {
    semiBanner.classList.remove('hidden');
    zoneDesc.style.display = 'none';
    hint.classList.add('hidden');
    editMode = false;
    resetSemiAuto();
  } else {
    semiBanner.classList.add('hidden');
    zoneDesc.style.display = '';
    semiScore = 10;
    zones = autoZones.map(z => ({ ...z }));
    zonesEdited = false;
    if (zones.length) { targetCx = zones[0].cx; targetCy = zones[0].cy; }
    renderZoneList();
  }
  showMethod();
  render();
}

function resetSemiAuto() {
  semiScore = 10;
  zones     = [];
  targetCx  = null;   // must re-click centre on each reset
  targetCy  = null;
  previewR  = 0;
  updateSemiStatus();
  renderZoneList();
  render();
}

function updateSemiStatus() {
  if (targetCx === null) {
    semiTitle.textContent =
      'Шаг 1 — щёлкните по ЦЕНТРУ мишени';
  } else if (semiScore === 10) {
    semiTitle.textContent =
      'Шаг 2 — подведите курсор к границе зоны 10 и щёлкните';
  } else if (semiScore > 0) {
    semiTitle.textContent =
      `Подведите курсор к границе зоны ${semiScore} и щёлкните`;
  } else {
    semiTitle.textContent = '✓ Все зоны заданы — подтвердите или поправьте.';
  }
}

// ── Helpers ───────────────────────────────────────────────────────────────

function effectiveR(z) {
  return z.rx !== undefined
    ? Math.round(Math.sqrt(z.rx * z.ry))
    : z.radius;
}

function drawZoneRing(z, selected) {
  const color = z.score >= 7 ? '#00e676' : '#ffab40';
  ctx.strokeStyle = selected ? '#ffffff' : color;
  ctx.lineWidth   = selected ? 2.5 : 1.5;
  ctx.fillStyle   = color;
  ctx.font        = 'bold 11px monospace';

  ctx.beginPath();
  if (z.rx !== undefined && z.ry !== undefined) {
    ctx.save();
    ctx.translate(z.cx, z.cy);
    ctx.rotate((z.angle || 0) * Math.PI / 180);
    ctx.ellipse(0, 0, z.rx, z.ry, 0, 0, Math.PI * 2);
    ctx.restore();
    ctx.stroke();
    ctx.fillText(String(z.score), z.cx - z.rx + 5, z.cy - z.ry + 14);
  } else {
    ctx.arc(z.cx, z.cy, z.radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillText(String(z.score),
      z.cx - z.radius + 5, z.cy - z.radius + 14);
  }
}

// Keep one decimal: the 10-ring is only ~10 px wide on a typical photo,
// so rounding to whole pixels on every mouse move visibly drifts the zones.
function round1(v) { return Math.round(v * 10) / 10; }
function fmt1(v) { return String(round1(v)).replace('.', ','); }

function scaleZone(z, ratio) {
  if (z.rx !== undefined && z.ry !== undefined) {
    return {
      ...z,
      rx: Math.max(1, round1(z.rx * ratio)),
      ry: Math.max(1, round1(z.ry * ratio)),
    };
  }
  return { ...z, radius: Math.max(4, round1(z.radius * ratio)) };
}

// Normalised radius of point (x, y) in the zone's own (rotated ellipse) frame:
// 1 on the ring, <1 inside, >1 outside.
function normRadius(z, x, y) {
  const dx = x - z.cx, dy = y - z.cy;
  if (z.rx === undefined || z.ry === undefined) return Math.hypot(dx, dy) / z.radius;
  const a = (z.angle || 0) * Math.PI / 180;
  const u =  dx * Math.cos(a) + dy * Math.sin(a);
  const v = -dx * Math.sin(a) + dy * Math.cos(a);
  return Math.hypot(u / z.rx, v / z.ry);
}

// Approximate pixel distance from (x, y) to the zone's ring along the ray
// from the centre (exact for circles, good enough for picking ellipses).
function ringDistance(z, x, y) {
  const d = Math.hypot(x - z.cx, y - z.cy);
  const nr = normRadius(z, x, y);
  return nr > 0 ? Math.abs(d - d / nr) : Infinity;
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function loadImage(src) {
  return new Promise(resolve => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.src = src;
  });
}

// ── Initialise ────────────────────────────────────────────────────────────

async function init() {
  statusEl.textContent = 'Сбор кадров для калибровки…';

  // Wait for first frame
  let attempts = 0;
  while (attempts < 60) {
    const [frameResp, statusResp] = await Promise.all([
      fetch('/calibrate/frame'),
      fetch('/status'),
    ]);
    const statusData = await statusResp.json().catch(() => ({}));

    if (statusData.error) {
      statusEl.textContent = '✗ Ошибка обработки: ' + statusData.error;
      statusEl.style.color = '#ef4444';
      return;
    }
    if (!statusData.running && attempts > 2) {
      statusEl.textContent =
        '✗ Обработка остановлена. Проверьте источник и начните заново.';
      statusEl.style.color = '#ef4444';
      return;
    }
    if (frameResp.status === 200) {
      const blob = await frameResp.blob();
      bgImage = await loadImage(URL.createObjectURL(blob));
      canvas.width  = bgImage.naturalWidth  || 640;
      canvas.height = bgImage.naturalHeight || 480;
      break;
    }
    await sleep(500);
    attempts++;
  }

  // Poll for auto-detected zones (used for centre in both modes)
  if (mode === 'semi') {
    // In semi-auto the centre comes from the user's first click (zone 10).
    // No auto-detection needed — skip the polling loop.
    statusEl.textContent = 'Готово. Щёлкните по центру мишени, чтобы начать.';
  } else {
    // Auto mode: poll for detected zones
    statusEl.textContent = 'Идёт автоматическая калибровка…';
    let zonesFound = false;
    for (let i = 0; i < 30; i++) {
      const resp = await fetch('/calibrate/zones');
      const data = await resp.json().catch(() => ({}));
      if (data && data.zones && data.zones.length) {
        zones = data.zones;
        autoZones = data.zones.map(z => ({ ...z }));
        targetCx = data.zones[0].cx;
        targetCy = data.zones[0].cy;
        autoMeta = { method: data.method || null, template: data.template || null,
                     detect_ms: data.detect_ms ?? null };
        statusEl.textContent = data.auto_detected
          ? '✓ Мишень найдена автоматически. Подтвердите или поправьте зоны.'
          : '⚠ Мишень не найдена — зоны по умолчанию. Попробуйте полуавтоматический режим.';
        showMethod();
        zonesFound = true;
        break;
      }
      await sleep(500);
    }
    if (!zonesFound) {
      statusEl.textContent =
        '⚠ Калибровка не завершилась. Поправьте зоны вручную или перейдите в полуавтоматический режим.';
    }
  }

  if (mode === 'semi') {
    resetSemiAuto();
  }
  renderZoneList();
  render();
}

// ── Render ────────────────────────────────────────────────────────────────

function render() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (bgImage) ctx.drawImage(bgImage, 0, 0, canvas.width, canvas.height);

  zones.forEach((z, i) => drawZoneRing(z, editMode && i === dragIdx));

  // Semi-auto: crosshair at confirmed centre
  if (mode === 'semi' && targetCx !== null) {
    ctx.save();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(targetCx - 14, targetCy); ctx.lineTo(targetCx + 14, targetCy);
    ctx.moveTo(targetCx, targetCy - 14); ctx.lineTo(targetCx, targetCy + 14);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(targetCx, targetCy, 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Semi-auto: live preview circle (all zones, once centre is known)
  if (mode === 'semi' && semiScore > 0 && previewR > 0 && targetCx !== null) {
    const color = semiScore >= 7 ? '#00e676' : '#ffab40';
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.globalAlpha = 0.65;
    ctx.beginPath();
    ctx.arc(targetCx, targetCy, previewR, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = color;
    ctx.font = 'bold 13px monospace';
    ctx.fillText(
      String(semiScore),
      targetCx - 6,
      targetCy - previewR - 6,
    );
  }

  // Centre crosshair
  const showCross = (editMode && zones.length) ||
                    (mode === 'semi' && targetCx !== null);
  if (showCross) {
    const cx = (zones.length ? zones[0].cx : targetCx) ?? canvas.width / 2;
    const cy = (zones.length ? zones[0].cy : targetCy) ?? canvas.height / 2;
    ctx.strokeStyle = 'rgba(255,255,255,0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy); ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12); ctx.lineTo(cx, cy + 12);
    ctx.stroke();
  }
}

// ── Zone list sidebar ─────────────────────────────────────────────────────

function renderZoneList() {
  const sorted = [...zones].sort((a, b) => b.score - a.score); // 10 → 1
  zonesList.innerHTML = sorted.map((z, i) => {
    const origIdx = zones.indexOf(z);
    const sizeLabel = z.rx !== undefined
      ? `${fmt1(z.rx)}×${fmt1(z.ry)} пкс`
      : `r = ${fmt1(z.radius)} пкс`;
    return `<div class="zone-row">
      <span>Кольцо ${i + 1} &nbsp;
        <small style="color:#4b5563">${sizeLabel}</small></span>
      <input type="number" min="0" max="10" value="${z.score}"
        ${editMode ? '' : 'disabled'}
        onchange="updateZoneScore(${origIdx}, this.value)">
      <span>очк.</span>
    </div>`;
  }).join('');
}

function updateZoneScore(idx, val) {
  zones[idx].score = parseInt(val) || 0;
  markEdited();
}

function markEdited() {
  if (!zonesEdited) { zonesEdited = true; showMethod(); }
}

function showMethod() {
  if (!methodEl) return;
  const method = mode === 'semi' ? 'semi_manual' : autoMeta.method;
  if (!method) { methodEl.textContent = ''; return; }
  const label = method === 'black_ellipse' && autoMeta.template === 'fitted'
    ? FITTED_RINGS_LABEL : (METHOD_LABELS[method] || method);
  let text = 'Метод: ' + label;
  if (mode !== 'semi' && autoMeta.detect_ms != null) text += `, ${Math.round(autoMeta.detect_ms)} мс`;
  if (zonesEdited && mode !== 'semi') text += ' · зоны поправлены вручную';
  methodEl.textContent = text;
  methodEl.classList.toggle('method-fallback', method === 'rings');
}

// ── Edit / confirm ────────────────────────────────────────────────────────

function enableEdit() {
  editMode = true;
  hint.classList.remove('hidden');
  renderZoneList();
  render();
}

async function confirmZones() {
  const semi = mode === 'semi';
  const payload = {
    zones,
    auto_detected: !semi,
    method: semi ? 'semi_manual' : autoMeta.method,
    template: semi ? null : autoMeta.template,
    detect_ms: semi ? null : autoMeta.detect_ms,
    edited: semi || zonesEdited,
  };
  const resp = await fetch('/calibrate/zones', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (resp.ok) window.location.href = '/session';
}

// ── Semi-auto: canvas click places next zone ──────────────────────────────

canvas.addEventListener('click', e => {
  if (mode !== 'semi') return;
  if (dragIdx !== -1) return;   // ignore if mid-drag in edit mode

  const { x, y } = getCanvasPos(e);

  // ── Step 1: set target centre ─────────────────────────────────────────
  if (targetCx === null) {
    targetCx = Math.round(x);
    targetCy = Math.round(y);
    previewR = 0;
    updateSemiStatus();
    render();
    return;
  }

  // ── Step 2+: all zones done? ──────────────────────────────────────────
  if (semiScore <= 0) return;

  // Place zone boundary at raw distance from known centre.
  // No server call, no snapping — the user sees the live preview circle
  // and clicks exactly on the ring line they want.
  const radius = Math.round(Math.hypot(x - targetCx, y - targetCy));
  zones = zones.filter(z => z.score !== semiScore);
  zones.push({ score: semiScore, cx: targetCx, cy: targetCy, radius });
  zones.sort((a, b) => b.score - a.score);   // innermost first

  semiScore--;
  previewR = 0;
  updateSemiStatus();
  renderZoneList();
  render();
});

// ── Semi-auto preview: live circle that follows the mouse ─────────────────


// ── Edit mode: drag interactions ──────────────────────────────────────────

canvas.addEventListener('mousedown', e => {
  if (!editMode) return;
  const { x, y } = getCanvasPos(e);
  dragIdx = -1; dragMode = '';

  // Pick the closest ring (true ellipse distance), not the first within tolerance.
  let bestIdx = -1, bestDist = Infinity;
  for (let i = 0; i < zones.length; i++) {
    const d = ringDistance(zones[i], x, y);
    if (d < bestDist) { bestDist = d; bestIdx = i; }
  }
  // The centre handle wins when the click is closer to it than to any ring:
  // the 10-ring is so small that its edge is always near the centre.
  let centreIdx = -1, centreDist = Infinity;
  for (let i = 0; i < zones.length; i++) {
    const d = Math.hypot(x - zones[i].cx, y - zones[i].cy);
    if (d < centreDist) { centreDist = d; centreIdx = i; }
  }
  if (centreDist <= 12 && centreDist <= bestDist) {
    dragIdx = centreIdx; dragMode = 'move';
  } else if (bestDist <= 12) {
    dragIdx = bestIdx; dragMode = 'resize';
  }
  render();
});

canvas.addEventListener('mousemove', e => {
  const { x, y } = getCanvasPos(e);

  // Semi-auto mode: show preview circle whenever centre is known
  if (mode === 'semi' && semiScore > 0 && targetCx !== null) {
    previewR = Math.round(Math.hypot(x - targetCx, y - targetCy));
    render();
    return;
  }

  // Edit mode drag
  if (dragIdx === -1 || !editMode) return;
  const z = zones[dragIdx];

  if (dragMode === 'resize') {
    // Scale so that the dragged ring passes through the cursor; for an ellipse
    // that is exactly the normalised radius of the cursor in the ring's frame.
    const ratio = normRadius(z, x, y);
    if (ratio > 0 && isFinite(ratio) && effectiveR(z) * ratio >= 2) {
      zones = zones.map(zz => scaleZone(zz, ratio));
    }
  } else {
    const dx = x - z.cx, dy = y - z.cy;
    zones = zones.map(zz => ({ ...zz, cx: zz.cx + dx, cy: zz.cy + dy }));
    // Keep targetCx/Cy in sync
    if (zones.length) { targetCx = zones[0].cx; targetCy = zones[0].cy; }
  }
  markEdited();
  renderZoneList();
  render();
});

canvas.addEventListener('mouseup',    () => { dragIdx = -1; dragMode = ''; });
canvas.addEventListener('mouseleave', () => { dragIdx = -1; dragMode = ''; });

// Double-click: move all zone centres (and targetCx/Cy) to clicked point
canvas.addEventListener('dblclick', e => {
  const { x, y } = getCanvasPos(e);
  targetCx = Math.round(x);
  targetCy = Math.round(y);
  if (zones.length) {
    zones = zones.map(z => ({ ...z, cx: targetCx, cy: targetCy }));
    if (mode !== 'semi') markEdited();
  }
  renderZoneList();
  render();
});

function getCanvasPos(e) {
  const rect   = canvas.getBoundingClientRect();
  const scaleX = canvas.width  / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top)  * scaleY,
  };
}

// ── Boot ──────────────────────────────────────────────────────────────────
init();
