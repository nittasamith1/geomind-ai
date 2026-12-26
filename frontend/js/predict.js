/**
 * GeoMind AI — Classical ML Traffic Forecast Controls & Result Renderer
 */

import { getApiBase, isHostedProd, resolveActiveApiBase } from './api.js';
import { escapeHtml } from './markdown.js';

const LEVEL_CONFIG = {
  'Very Low':  { cls: 'theme-verylow',  bar: 'linear-gradient(90deg, #059669, #34d399)' },
  'Low':       { cls: 'theme-low',      bar: 'linear-gradient(90deg, #059669, #34d399)' },
  'Moderate':  { cls: 'theme-moderate', bar: 'linear-gradient(90deg, #d97706, #fbbf24)' },
  'High':      { cls: 'theme-high',     bar: 'linear-gradient(90deg, #ea580c, #fb923c)' },
  'Very High': { cls: 'theme-veryhigh', bar: 'linear-gradient(90deg, #dc2626, #f87171)' },
  'Severe':    { cls: 'theme-severe',   bar: 'linear-gradient(90deg, #991b1b, #ef4444)' },
};

const SCENARIO_PRESETS = {
  rush_morning: { dt: '2026-10-06T08:00', temp: 15, weather: 'Clear',  road: 'Dry / Normal',       rain: 0, snow: 0, clouds: 10 },
  night_empty:  { dt: '2026-10-06T02:00', temp: 10, weather: 'Clear',  road: 'Dry / Normal',       rain: 0, snow: 0, clouds: 0  },
  midday_flow:  { dt: '2026-10-06T12:00', temp: 22, weather: 'Clouds', road: 'Dry / Normal',       rain: 0, snow: 0, clouds: 40 },
  rush_evening: { dt: '2026-10-06T17:00', temp: 19, weather: 'Clear',  road: 'Dry / Normal',       rain: 0, snow: 0, clouds: 20 },
  weekend_sun:  { dt: '2026-10-11T14:00', temp: 23, weather: 'Clear',  road: 'Dry / Normal',       rain: 0, snow: 0, clouds: 15 },
  snowstorm:    { dt: '2026-10-06T08:00', temp: -6, weather: 'Snow',   road: 'Snow / Ice Covered', rain: 0, snow: 6, clouds: 95 },
};

export function setDateTimeToNow() {
  const now = new Date();
  now.setMinutes(0, 0, 0);
  const tzOffset = now.getTimezoneOffset() * 60000;
  const localISOTime = new Date(now.getTime() - tzOffset).toISOString().slice(0, 16);
  document.getElementById('date_time').value = localISOTime;
}

export function updateTemperature() {
  const tempInput = document.getElementById('temp_celsius');
  const tempFeedback = document.getElementById('tempFeedback');
  const tempKelvinLabel = document.getElementById('tempKelvinLabel');
  const c = parseFloat(tempInput.value);

  if (Number.isNaN(c)) {
    tempFeedback.textContent = '— °C';
    tempKelvinLabel.textContent = '— K';
    return;
  }
  tempFeedback.textContent = `${c.toFixed(1)} °C`;
  tempKelvinLabel.textContent = `${(c + 273.15).toFixed(2)} K`;
  tempFeedback.style.color = c <= 0 ? '#60a5fa' : (c >= 32 ? '#f87171' : 'var(--cyan)');
}

export function updateCloudPercentage(val) {
  document.getElementById('cloudPercentageText').textContent = `${val}%`;
}

export function syncRoadCondition(weather) {
  const roadSelect = document.getElementById('road_condition');
  const rainInput = document.getElementById('rain_1h');
  const snowInput = document.getElementById('snow_1h');

  if (weather === 'Snow') {
    roadSelect.value = 'Snow / Ice Covered';
    if (parseFloat(snowInput.value) === 0) snowInput.value = '1.0';
  } else if (['Rain', 'Drizzle', 'Thunderstorm'].includes(weather)) {
    roadSelect.value = 'Wet / Damp';
    if (parseFloat(rainInput.value) === 0) rainInput.value = '2.0';
  } else if (weather === 'Clear' || weather === 'Clouds') {
    roadSelect.value = 'Dry / Normal';
    rainInput.value = '0';
    snowInput.value = '0';
  }
}

export function showError(msg) {
  const card = document.getElementById('errorCard');
  card.innerHTML = `⚠️ <strong>Validation Error:</strong> ${escapeHtml(msg)}`;
  card.classList.add('visible');
  card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function animateVolume(target) {
  const el = document.getElementById('resVolume');
  const duration = 750;
  const startTime = performance.now();

  function step(now) {
    const progress = Math.min((now - startTime) / duration, 1);
    const ease = 1 - Math.pow(1 - progress, 3);
    el.textContent = Math.round(ease * target).toLocaleString();
    if (progress < 1) {
      requestAnimationFrame(step);
    } else {
      el.textContent = target.toLocaleString();
    }
  }
  requestAnimationFrame(step);
}

function renderPredictionResult(data) {
  const resultCard = document.getElementById('resultCard');
  const volume = Math.round(data.predicted_traffic_volume);
  const level = data.traffic_level || 'Moderate';
  const config = LEVEL_CONFIG[level] || LEVEL_CONFIG.Moderate;

  animateVolume(volume);

  const badge = document.getElementById('resBadge');
  badge.className = `status-badge ${config.cls}`;
  document.getElementById('resBadgeText').textContent = level;

  const pct = data.congestion_pct !== undefined
    ? data.congestion_pct
    : Math.min(100, Math.round((volume / 7000) * 100));
  const bar = document.getElementById('resBar');
  bar.style.background = config.bar;
  setTimeout(() => { bar.style.width = `${pct}%`; }, 50);

  document.getElementById('resSummary').textContent =
    data.summary || 'Forecast generated from temporal and meteorological telemetry.';

  const modelTitle = data.model_used.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
  document.getElementById('resModel').textContent = modelTitle;
  document.getElementById('resTimestamp').textContent = data.input_datetime.slice(11, 16);
  document.getElementById('resCongestion').textContent = `${pct}% Cap`;
  document.getElementById('resLatency').textContent = `${data.inference_ms} ms`;

  const shapBox = document.getElementById('shapExplanationBox');
  const shapBtn = document.getElementById('btnExplainShap');
  if (shapBox) shapBox.style.display = 'none';
  if (shapBtn) shapBtn.innerHTML = '<span>🔍</span> Explain Prediction with SHAP';

  resultCard.classList.add('visible');
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

export function collectObservationFromForm() {
  const dtRaw = document.getElementById('date_time').value;
  const isoDateTime = dtRaw && dtRaw.length === 16 ? `${dtRaw}:00` : dtRaw;
  const cVal = parseFloat(document.getElementById('temp_celsius').value);
  return {
    isoDateTime,
    cVal,
    observation: {
      date_time: isoDateTime,
      temp: +(cVal + 273.15).toFixed(2),
      rain_1h: parseFloat(document.getElementById('rain_1h').value) || 0.0,
      snow_1h: parseFloat(document.getElementById('snow_1h').value) || 0.0,
      clouds_all: parseFloat(document.getElementById('clouds_all').value) || 0.0,
      weather_main: document.getElementById('weather_main').value,
      road_condition: document.getElementById('road_condition').value,
      holiday: document.getElementById('holiday').value,
    },
  };
}

export async function executePrediction() {
  const btn = document.getElementById('btnPredict');
  const btnText = document.getElementById('btnText');
  const errorCard = document.getElementById('errorCard');

  errorCard.classList.remove('visible');
  errorCard.textContent = '';

  const { isoDateTime, cVal, observation } = collectObservationFromForm();
  if (!isoDateTime) {
    showError('Please select a valid date and time.');
    return;
  }
  if (Number.isNaN(cVal) || cVal < -50 || cVal > 60) {
    showError('Please enter a realistic ambient temperature between -50°C and 60°C.');
    return;
  }

  const selectedModel = document.querySelector('input[name="model_type"]:checked').value;
  btn.disabled = true;
  btnText.textContent = 'Forecasting Traffic...';

  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ observation, model_type: selectedModel }),
    });
    const data = await resp.json();

    if (!resp.ok) {
      showError(data.detail || data.message || 'Prediction request failed.');
      return;
    }
    renderPredictionResult(data);
  } catch (_) {
    showError(
      isHostedProd
        ? 'Cloud backend is still waking up or temporarily busy. Please wait a few seconds and try predicting again.'
        : 'Unable to connect to GeoMind backend. Please ensure the server is running (run: python main.py).'
    );
  } finally {
    btn.disabled = false;
    btnText.textContent = 'Predict Traffic Volume';
  }
}

export function applyScenario(type) {
  const preset = SCENARIO_PRESETS[type];
  if (!preset) return;

  document.getElementById('date_time').value = preset.dt;
  document.getElementById('temp_celsius').value = preset.temp;
  document.getElementById('weather_main').value = preset.weather;
  document.getElementById('road_condition').value = preset.road;
  document.getElementById('holiday').value = 'None';
  document.getElementById('rain_1h').value = preset.rain;
  document.getElementById('snow_1h').value = preset.snow;
  document.getElementById('clouds_all').value = preset.clouds;

  updateTemperature();
  updateCloudPercentage(preset.clouds);
  executePrediction();
}
