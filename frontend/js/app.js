/**
 * GeoMind AI — Main Application Bootstrap & Event Orchestration
 */

import { checkBackendHealth } from './api.js';
import {
  applyScenario,
  executePrediction,
  setDateTimeToNow,
  syncRoadCondition,
  updateCloudPercentage,
  updateTemperature,
} from './predict.js';
import { toggleShapExplanation } from './shap.js';
import { runCompare } from './compare.js';
import { generateAiReport, loadAnalytics } from './analytics.js';
import { loadSimPreset, runScenarioSimulation } from './scenarios.js';
import {
  exportToFirebaseStorage,
  loadStorageModelsList,
  syncModelsToFirebaseStorage,
  updateStorageStatus,
} from './storage.js';
import { checkAiStatus, executeAiChat, handleAiChatSubmit } from './assistant.js';

const TAB_NAMES = ['predict', 'compare', 'analytics', 'scenarios', 'assistant'];

function switchTab(name) {
  TAB_NAMES.forEach(t => {
    document.getElementById(`panel-${t}`)?.classList.toggle('active', t === name);
    document.getElementById(`tab-${t}`)?.classList.toggle('active', t === name);
  });
  if (name === 'analytics') loadAnalytics();
  if (name === 'assistant') checkAiStatus();
}

function bindEvents() {
  // Navigation tabs
  document.querySelectorAll('.nav-tab[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Predict form & scenarios
  document.getElementById('btnNow')?.addEventListener('click', setDateTimeToNow);
  document.getElementById('temp_celsius')?.addEventListener('input', updateTemperature);
  document.getElementById('weather_main')?.addEventListener('change', e => syncRoadCondition(e.target.value));
  document.getElementById('clouds_all')?.addEventListener('input', e => updateCloudPercentage(e.target.value));
  document.getElementById('btnPredict')?.addEventListener('click', executePrediction);

  document.querySelectorAll('[data-scenario]').forEach(chip => {
    chip.addEventListener('click', () => applyScenario(chip.dataset.scenario));
  });

  document.querySelectorAll('input[name="model_type"]').forEach(radio => {
    radio.addEventListener('change', () => {
      if (document.getElementById('resultCard')?.classList.contains('visible')) {
        executePrediction();
      }
    });
  });

  // SHAP Explainability
  document.getElementById('btnExplainShap')?.addEventListener('click', toggleShapExplanation);

  // Firebase Cloud Storage
  document.getElementById('btnExportStorage')?.addEventListener('click', exportToFirebaseStorage);
  document.getElementById('btnSyncStorage')?.addEventListener('click', syncModelsToFirebaseStorage);
  document.getElementById('btnListStorage')?.addEventListener('click', loadStorageModelsList);

  // Compare Models
  document.getElementById('btnCompare')?.addEventListener('click', runCompare);

  // Analytics & AI Reports
  document.getElementById('btnRefreshAnalytics')?.addEventListener('click', loadAnalytics);
  document.getElementById('btnGenerateReport')?.addEventListener('click', generateAiReport);
  document.getElementById('btnCloseReport')?.addEventListener('click', () => {
    const card = document.getElementById('aiReportCard');
    if (card) card.style.display = 'none';
  });

  // What-If Scenario Simulator
  document.querySelectorAll('[data-sim-preset]').forEach(chip => {
    chip.addEventListener('click', () => loadSimPreset(chip.dataset.simPreset));
  });
  document.getElementById('btnRunSim')?.addEventListener('click', runScenarioSimulation);

  // AI Assistant Chat
  document.querySelectorAll('[data-ai-prompt]').forEach(chip => {
    chip.addEventListener('click', () => {
      switchTab('assistant');
      executeAiChat(chip.dataset.aiPrompt);
    });
  });
  document.getElementById('aiChatForm')?.addEventListener('submit', handleAiChatSubmit);
}

function initApp() {
  setDateTimeToNow();
  updateTemperature();
  bindEvents();

  const onHealthy = () => {
    checkAiStatus();
    updateStorageStatus();
  };
  checkBackendHealth(onHealthy);
  updateStorageStatus();
  setInterval(() => {
    checkBackendHealth(onHealthy);
    updateStorageStatus();
  }, 15000);
}

document.addEventListener('DOMContentLoaded', initApp);
