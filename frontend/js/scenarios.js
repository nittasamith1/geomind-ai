/**
 * GeoMind AI — Counterfactual What-If Traffic Scenario Simulator
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { formatMarkdownToHtml } from './markdown.js';

const SIM_PRESETS = {
  rush_vs_storm: {
    a: { dt: '2026-10-01T08:00', temp: '20', weather: 'Clear', rain: '0' },
    b: { dt: '2026-10-01T08:00', temp: '12', weather: 'Thunderstorm', rain: '20' },
  },
  peak_vs_night: {
    a: { dt: '2026-10-01T08:00', temp: '18', weather: 'Clear', rain: '0' },
    b: { dt: '2026-10-01T02:00', temp: '10', weather: 'Clear', rain: '0' },
  },
  temp_drop: {
    a: { dt: '2026-10-01T14:00', temp: '25', weather: 'Clear', rain: '0' },
    b: { dt: '2026-10-01T14:00', temp: '-5', weather: 'Snow', rain: '0' },
  },
};

export function loadSimPreset(presetKey) {
  const preset = SIM_PRESETS[presetKey];
  if (!preset) return;

  document.getElementById('simA_dt').value = preset.a.dt;
  document.getElementById('simA_temp').value = preset.a.temp;
  document.getElementById('simA_weather').value = preset.a.weather;
  document.getElementById('simA_rain').value = preset.a.rain;

  document.getElementById('simB_dt').value = preset.b.dt;
  document.getElementById('simB_temp').value = preset.b.temp;
  document.getElementById('simB_weather').value = preset.b.weather;
  document.getElementById('simB_rain').value = preset.b.rain;

  runScenarioSimulation();
}

export async function runScenarioSimulation() {
  const btn = document.getElementById('btnRunSim');
  const card = document.getElementById('simResultsCard');
  btn.disabled = true;
  btn.textContent = '⏳ Running Multi-Scenario Inference...';

  const aTempRaw = parseFloat(document.getElementById('simA_temp').value);
  const aRainRaw = parseFloat(document.getElementById('simA_rain').value);
  const aWeather = document.getElementById('simA_weather').value || 'Clear';
  const scenarioA = {
    name: 'Scenario A (Baseline)',
    date_time: document.getElementById('simA_dt').value || '2026-10-01T08:00',
    temp: Number.isNaN(aTempRaw) ? 20.0 : aTempRaw,
    weather_main: aWeather,
    rain_1h: Number.isNaN(aRainRaw) ? 0.0 : aRainRaw,
    snow_1h: aWeather === 'Snow' ? 4.0 : 0.0,
    clouds_all: aWeather === 'Clear' ? 20.0 : 75.0,
    holiday: 'None',
    model_type: 'xgboost',
  };

  const bTempRaw = parseFloat(document.getElementById('simB_temp').value);
  const bRainRaw = parseFloat(document.getElementById('simB_rain').value);
  const bWeather = document.getElementById('simB_weather').value || 'Rain';
  const scenarioB = {
    name: 'Scenario B (Counterfactual)',
    date_time: document.getElementById('simB_dt').value || '2026-10-01T08:00',
    temp: Number.isNaN(bTempRaw) ? 12.0 : bTempRaw,
    weather_main: bWeather,
    rain_1h: Number.isNaN(bRainRaw) ? 15.0 : bRainRaw,
    snow_1h: bWeather === 'Snow' ? 4.0 : 0.0,
    clouds_all: bWeather === 'Clear' ? 20.0 : 85.0,
    holiday: 'None',
    model_type: 'xgboost',
  };

  try {
    await resolveActiveApiBase();
    const res = await fetch(`${getApiBase()}/ai/scenario`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario_a: scenarioA, scenario_b: scenarioB }),
    });
    const data = await res.json();
    if (res.ok && data.status === 'success') {
      card.style.display = 'block';

      const d = data.comparison_delta;
      const pill = document.getElementById('simDeltaPill');
      const isPos = d.volume_delta_veh_hr >= 0;
      pill.textContent = `Δ ${isPos ? '+' : ''}${d.volume_delta_veh_hr.toLocaleString()} veh/hr (${isPos ? '+' : ''}${d.percent_change}%)`;
      pill.style.background = isPos ? 'rgba(239,68,68,0.15)' : 'rgba(16,185,129,0.15)';
      pill.style.color = isPos ? '#f87171' : '#34d399';
      pill.style.border = `1px solid ${isPos ? 'rgba(239,68,68,0.3)' : 'rgba(16,185,129,0.3)'}`;

      document.getElementById('simA_vol').textContent = `${data.scenario_a.predicted_volume.toLocaleString()} veh/hr`;
      document.getElementById('simA_meta').textContent = `${data.scenario_a.traffic_level} • ${data.scenario_a.congestion_capacity_pct}% Capacity`;

      document.getElementById('simB_vol').textContent = `${data.scenario_b.predicted_volume.toLocaleString()} veh/hr`;
      document.getElementById('simB_meta').textContent = `${data.scenario_b.traffic_level} • ${data.scenario_b.congestion_capacity_pct}% Capacity`;

      document.getElementById('simExplanation').innerHTML = formatMarkdownToHtml(data.ai_explanation);
    } else {
      window.alert(`Scenario simulation failed: ${data.detail || 'Error'}`);
    }
  } catch (_) {
    window.alert('Network error communicating with /ai/scenario');
  } finally {
    btn.disabled = false;
    btn.textContent = '⚡ Simulate & Compare Scenarios';
  }
}
