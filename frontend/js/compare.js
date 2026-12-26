/**
 * GeoMind AI — Multi-Model Side-by-Side Comparison
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { escapeHtml } from './markdown.js';
import { collectObservationFromForm } from './predict.js';

const MODEL_LABELS = {
  xgboost: '⚡ XGBoost',
  random_forest: '🌲 Random Forest',
  ridge_regression: '📈 Ridge',
};

function renderCompare(data) {
  const grid = document.getElementById('compareGrid');
  const sub = document.getElementById('compareSubtitle');
  sub.textContent = `${data.input_datetime.slice(0, 16).replace('T', ' ')}  ·  ${data.weather}`;

  grid.innerHTML = data.results.map((r, i) => `
    <div class="compare-card ${i === 0 ? 'best' : ''}">
      ${i === 0 ? '<div style="font-size:0.65rem;color:#34d399;font-weight:700;letter-spacing:0.5px;margin-bottom:6px;">✓ BEST MODEL</div>' : ''}
      <div class="compare-model-name">${escapeHtml(MODEL_LABELS[r.model] || r.model)}</div>
      <div class="compare-volume">${Math.round(r.predicted_traffic_volume).toLocaleString()}</div>
      <div style="font-size:0.72rem;color:var(--text-dim);margin-bottom:6px;">veh/hr</div>
      <div class="compare-level">${escapeHtml(r.traffic_level)}</div>
      <div style="margin-top:8px;height:4px;background:rgba(255,255,255,0.06);border-radius:999px;overflow:hidden;">
        <div style="height:100%;width:${Number(r.congestion_pct) || 0}%;background:linear-gradient(90deg,#7c3aed,#2563eb);border-radius:999px;"></div>
      </div>
      <div style="font-size:0.68rem;color:var(--text-dim);margin-top:4px;">${Number(r.congestion_pct) || 0}% capacity</div>
    </div>`
  ).join('');

  document.getElementById('compareResults').style.display = 'block';
}

export async function runCompare() {
  const btn = document.getElementById('btnCompare');
  const txt = document.getElementById('compareText');
  const errEl = document.getElementById('compareError');
  errEl.classList.remove('visible');

  const { isoDateTime, cVal, observation } = collectObservationFromForm();
  if (!isoDateTime) {
    errEl.textContent = '⚠️ Switch to the Predict tab and fill in the date/time first.';
    errEl.classList.add('visible');
    return;
  }
  if (Number.isNaN(cVal)) {
    errEl.textContent = '⚠️ Fill in temperature on the Predict tab first.';
    errEl.classList.add('visible');
    return;
  }

  btn.disabled = true;
  txt.textContent = 'Comparing...';

  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/predict/compare`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ observation, model_type: 'xgboost' }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      errEl.textContent = `⚠️ ${data.detail || 'Compare failed.'}`;
      errEl.classList.add('visible');
      return;
    }
    renderCompare(data);
  } catch (_) {
    errEl.textContent = '⚠️ Cannot reach backend. Make sure the server is running.';
    errEl.classList.add('visible');
  } finally {
    btn.disabled = false;
    txt.textContent = 'Compare All 3 Models';
  }
}
