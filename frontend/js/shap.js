/**
 * GeoMind AI — SHAP Local Attribution Visualizer
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { escapeHtml, formatMarkdownToHtml } from './markdown.js';

function renderShapVisualizer(data) {
  document.getElementById('shapBaseValPill').textContent =
    `Baseline (E[X]): ${data.base_value.toLocaleString()} veh/hr`;
  document.getElementById('shapSummaryText').innerHTML =
    formatMarkdownToHtml(data.natural_language_explanation);

  const container = document.getElementById('shapBarsContainer');
  container.innerHTML = '';

  const maxVal = Math.max(...data.feature_contributions.map(f => f.abs_magnitude), 1.0);

  data.feature_contributions.forEach(f => {
    const isPos = f.shap_value >= 0;
    const barWidth = Math.min(100, Math.round((f.abs_magnitude / maxVal) * 100));
    const barColor = isPos
      ? 'linear-gradient(90deg, #10b981 0%, #06b6d4 100%)'
      : 'linear-gradient(90deg, #f59e0b 0%, #f43f5e 100%)';
    const sign = isPos ? '+' : '';

    const row = document.createElement('div');
    row.style.cssText = 'background:rgba(255,255,255,0.03); border-radius:8px; padding:10px 14px; border:1px solid rgba(255,255,255,0.06);';
    row.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-size:0.84rem;">
        <span style="font-weight:700; color:var(--text);">${escapeHtml(f.feature)}</span>
        <span style="font-family:'JetBrains Mono', monospace; font-weight:700; color:${isPos ? '#34d399' : '#fb7185'};">
          ${sign}${f.shap_value.toLocaleString()} veh/hr
        </span>
      </div>
      <div style="background:rgba(255,255,255,0.08); border-radius:999px; height:8px; overflow:hidden; margin-bottom:6px;">
        <div style="width:${barWidth}%; height:100%; background:${barColor}; border-radius:999px; transition:width 0.4s ease;"></div>
      </div>
      <div style="font-size:0.75rem; color:var(--text-dim); line-height:1.4;">${escapeHtml(f.description)}</div>
    `;
    container.appendChild(row);
  });
}

export async function toggleShapExplanation() {
  const box = document.getElementById('shapExplanationBox');
  const btn = document.getElementById('btnExplainShap');
  const summaryEl = document.getElementById('shapSummaryText');
  const barsEl = document.getElementById('shapBarsContainer');

  if (box.style.display === 'block') {
    box.style.display = 'none';
    btn.innerHTML = '<span>🔍</span> Explain Prediction with SHAP';
    return;
  }

  box.style.display = 'block';
  btn.innerHTML = '<span>⏳</span> Computing SHAP Attributions...';
  if (summaryEl) summaryEl.textContent = '⏳ Computing SHAP feature attributions for your current forecast...';
  if (barsEl) barsEl.innerHTML = '';

  try {
    await resolveActiveApiBase();

    const dtEl = document.getElementById('date_time');
    let dt = (dtEl && dtEl.value) ? dtEl.value : '2026-10-01T08:00:00';
    if (dt.length === 16) dt += ':00';

    const parsedTemp = parseFloat(document.getElementById('temp_celsius')?.value);
    const temp = Number.isNaN(parsedTemp) ? 20.0 : parsedTemp;
    const weather = document.getElementById('weather_main')?.value || 'Clear';
    const parsedRain = parseFloat(document.getElementById('rain_1h')?.value);
    const rain = Number.isNaN(parsedRain) ? 0.0 : parsedRain;
    const parsedSnow = parseFloat(document.getElementById('snow_1h')?.value);
    const snow = Number.isNaN(parsedSnow) ? 0.0 : parsedSnow;
    const parsedClouds = parseFloat(document.getElementById('clouds_all')?.value);
    const clouds = Number.isNaN(parsedClouds) ? 20.0 : parsedClouds;
    const holiday = document.getElementById('holiday')?.value || 'None';

    const res = await fetch(`${getApiBase()}/ai/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        date_time: dt,
        temp,
        weather_main: weather,
        rain_1h: rain,
        snow_1h: snow,
        clouds_all: clouds,
        holiday,
        top_n: 6,
      }),
    });
    const data = await res.json();
    if (res.ok && data.status === 'success') {
      renderShapVisualizer(data);
      btn.innerHTML = '<span>✕</span> Hide SHAP Explanation';
    } else {
      if (summaryEl) summaryEl.textContent = `⚠️ Could not compute SHAP: ${data.detail || 'Internal error'}`;
      btn.innerHTML = '<span>🔍</span> Retry SHAP Explanation';
    }
  } catch (_) {
    if (summaryEl) summaryEl.textContent = '⚠️ Network error fetching SHAP explanation.';
    btn.innerHTML = '<span>🔍</span> Retry SHAP Explanation';
  }
}
