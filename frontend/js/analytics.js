/**
 * GeoMind AI — Cloud Firestore Telemetry Analytics & Executive AI Reports
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { formatMarkdownToHtml } from './markdown.js';

let chartModel = null;
let chartHourly = null;
let chartLevel = null;

function renderAnalytics(d) {
  const content = document.getElementById('analyticsContent');

  if (d.total_predictions === 0) {
    content.innerHTML = '<div class="analytics-empty">No predictions logged yet. Make some predictions on the <strong>Predict</strong> tab — each one is stored in Cloud Firestore and will appear here!</div>';
    return;
  }

  const uptime = d.session?.uptime_seconds || 0;
  const uptimeStr = uptime < 60 ? `${uptime}s` : uptime < 3600 ? `${Math.floor(uptime / 60)}m` : `${(uptime / 3600).toFixed(1)}h`;

  content.innerHTML = `
    <div class="analytics-grid">
      <div class="stat-tile">
        <div class="stat-tile-val">${Number(d.total_predictions).toLocaleString()}</div>
        <div class="stat-tile-label">Total Predictions</div>
      </div>
      <div class="stat-tile">
        <div class="stat-tile-val">${d.avg_volume_veh_hr?.toLocaleString() ?? '0'}</div>
        <div class="stat-tile-label">Avg Traffic (veh/hr)</div>
      </div>
      <div class="stat-tile">
        <div class="stat-tile-val">${Number(d.avg_inference_ms) || 0} ms</div>
        <div class="stat-tile-label">Avg Inference Latency</div>
      </div>
      <div class="stat-tile">
        <div class="stat-tile-val">${uptimeStr}</div>
        <div class="stat-tile-label">API Uptime</div>
      </div>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px;">
      <div class="chart-wrap">
        <div class="chart-title">🤖 Model Usage</div>
        <canvas id="chartModel" height="200"></canvas>
      </div>
      <div class="chart-wrap">
        <div class="chart-title">🚦 Traffic Levels</div>
        <canvas id="chartLevel" height="200"></canvas>
      </div>
    </div>

    <div class="chart-wrap">
      <div class="chart-title">🕐 Average Traffic Volume by Hour of Day</div>
      <canvas id="chartHourly" height="120"></canvas>
    </div>
  `;

  if (typeof window.Chart === 'undefined') return;

  window.Chart.defaults.color = '#94a3b8';
  window.Chart.defaults.font.family = "'Plus Jakarta Sans', sans-serif";

  const COLORS = ['#8b5cf6', '#06b6d4', '#10b981', '#f59e0b', '#f43f5e', '#3b82f6'];

  if (chartModel) chartModel.destroy();
  const modelLabels = Object.keys(d.by_model || {}).map(m =>
    m.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())
  );
  chartModel = new window.Chart(document.getElementById('chartModel'), {
    type: 'doughnut',
    data: {
      labels: modelLabels,
      datasets: [{ data: Object.values(d.by_model || {}), backgroundColor: COLORS, borderWidth: 2, borderColor: '#070716' }],
    },
    options: { plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, padding: 12 } } }, cutout: '65%' },
  });

  if (chartLevel) chartLevel.destroy();
  const LEVEL_COLORS = {
    'Very Low': '#34d399',
    Low: '#34d399',
    Moderate: '#fbbf24',
    High: '#fb923c',
    'Very High': '#f87171',
    Severe: '#ef4444',
    Unknown: '#64748b',
  };
  const levelKeys = Object.keys(d.by_level || {});
  chartLevel = new window.Chart(document.getElementById('chartLevel'), {
    type: 'doughnut',
    data: {
      labels: levelKeys,
      datasets: [{
        data: Object.values(d.by_level || {}),
        backgroundColor: levelKeys.map(k => LEVEL_COLORS[k] || '#8b5cf6'),
        borderWidth: 2,
        borderColor: '#070716',
      }],
    },
    options: { plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, padding: 12 } } }, cutout: '65%' },
  });

  if (chartHourly) chartHourly.destroy();
  const hours = Array.from({ length: 24 }, (_, i) => i);
  const hourlyData = hours.map(h => d.hourly_avg_volume?.[h] ?? null);
  chartHourly = new window.Chart(document.getElementById('chartHourly'), {
    type: 'bar',
    data: {
      labels: hours.map(h => `${String(h).padStart(2, '0')}:00`),
      datasets: [{
        label: 'Avg veh/hr',
        data: hourlyData,
        backgroundColor: hours.map(h =>
          (h >= 7 && h <= 9) || (h >= 16 && h <= 18) ? 'rgba(244,63,94,0.7)' : 'rgba(139,92,246,0.5)'
        ),
        borderRadius: 4,
        borderSkipped: false,
      }],
    },
    options: {
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { maxRotation: 0, font: { size: 10 } } },
        y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { font: { size: 10 } } },
      },
      plugins: { legend: { display: false } },
    },
  });
}

export async function loadAnalytics() {
  const btn = document.getElementById('btnRefreshAnalytics');
  const icon = document.getElementById('refreshIcon');
  const content = document.getElementById('analyticsContent');
  btn.disabled = true;
  icon.textContent = '⏳';

  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/analytics`);
    if (!resp.ok) {
      content.innerHTML = '<div class="analytics-empty">Could not load analytics. Backend may not be connected to Firestore.</div>';
      return;
    }
    const d = await resp.json();
    renderAnalytics(d);
  } catch (_) {
    content.innerHTML = '<div class="analytics-empty">Cannot reach backend. Make sure the server is running.</div>';
  } finally {
    btn.disabled = false;
    icon.textContent = '🔄';
  }
}

export async function generateAiReport() {
  const btn = document.getElementById('btnGenerateReport');
  const card = document.getElementById('aiReportCard');
  const content = document.getElementById('aiReportContent');
  const icon = document.getElementById('reportIcon');

  card.style.display = 'block';
  content.innerHTML = '<div style="display:flex; align-items:center; gap:8px; color:#38bdf8;"><span>⏳</span> Compiling telemetry and synthesizing executive intelligence report...</div>';
  btn.disabled = true;
  icon.textContent = '⏳';

  try {
    await resolveActiveApiBase();
    const res = await fetch(`${getApiBase()}/ai/report?limit=200`);
    const data = await res.json();
    if (res.ok && data.status === 'success') {
      content.innerHTML = formatMarkdownToHtml(data.report_markdown);
    } else {
      content.textContent = `⚠️ ${data.summary || data.detail || 'Could not generate report.'}`;
    }
  } catch (_) {
    content.textContent = '⚠️ Network error loading executive report.';
  } finally {
    btn.disabled = false;
    icon.textContent = '📑';
  }
}
