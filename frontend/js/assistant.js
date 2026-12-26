/**
 * GeoMind AI — Conversational Traffic Assistant Chat Client
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { escapeHtml, formatMarkdownToHtml } from './markdown.js';

const TOOL_DISPLAY_NAMES = {
  execute_traffic_prediction: 'XGBoost Forecast + SHAP',
  execute_shap_explanation: 'SHAP Attribution',
  execute_model_comparison: 'Model Comparison',
  execute_traffic_analytics: 'Telemetry Analytics',
};

const aiChatHistory = [];

export async function checkAiStatus() {
  try {
    await resolveActiveApiBase();
    const res = await fetch(`${getApiBase()}/ai/status`);
    if (res.ok) {
      const data = await res.json();
      const pill = document.getElementById('aiStatusPill');
      if (pill) {
        if (data.gemini_configured) {
          pill.textContent = `⚡ Live Gemini (${data.active_model})`;
          pill.style.background = 'rgba(16, 185, 129, 0.15)';
          pill.style.color = '#34d399';
          pill.style.borderColor = 'rgba(16, 185, 129, 0.35)';
        } else {
          pill.textContent = '🤖 Guided Traffic AI (Offline)';
          pill.style.background = 'rgba(139, 92, 246, 0.15)';
          pill.style.color = '#c4b5fd';
        }
      }
    }
  } catch (_) {
    // Non-fatal status indicator error
  }
}

function appendChatBubble(role, text, latencyMs, toolExecuted, isLiveGemini) {
  const container = document.getElementById('aiChatContainer');
  const el = document.createElement('div');
  el.className = `ai-msg ${role}`;
  const avatar = role === 'user' ? '👤' : '🤖';

  const formatted = role === 'user'
    ? escapeHtml(text).replace(/\n/g, '<br/>')
    : formatMarkdownToHtml(text);

  let meta = '';
  if (role === 'assistant') {
    const niceTool = TOOL_DISPLAY_NAMES[toolExecuted] || toolExecuted;
    const toolBadge = niceTool
      ? `<span style="background:rgba(16,185,129,0.15); color:#34d399; border:1px solid rgba(16,185,129,0.3); border-radius:4px; padding:2px 6px; margin-right:6px;">✓ ${escapeHtml(niceTool)}</span>`
      : '';
    const modeLabel = isLiveGemini ? 'Gemini AI' : 'Offline Mode';
    meta = `<div style="font-size:0.7rem; color:var(--text-dim); margin-top:8px; font-family:'JetBrains Mono', monospace; display:flex; align-items:center; flex-wrap:wrap; gap:4px;">${toolBadge}<span>⚡ ${Number(latencyMs) || 0}ms • ${modeLabel}</span></div>`;
  }

  el.innerHTML = `
    <div class="ai-msg-avatar">${avatar}</div>
    <div class="ai-msg-bubble">
      ${formatted}
      ${meta}
    </div>
  `;
  container.appendChild(el);
  container.scrollTop = container.scrollHeight;
}

export async function executeAiChat(message) {
  const container = document.getElementById('aiChatContainer');
  const sendBtn = document.getElementById('aiChatSendBtn');
  const sendIcon = document.getElementById('aiSendIcon');

  appendChatBubble('user', message);

  const loadingId = `aiLoadingBubble_${Date.now()}`;
  const loadingEl = document.createElement('div');
  loadingEl.id = loadingId;
  loadingEl.className = 'ai-msg assistant';
  loadingEl.innerHTML = `
    <div class="ai-msg-avatar">🤖</div>
    <div class="ai-msg-bubble">
      <div class="ai-typing-indicator">
        <span class="ai-typing-dot"></span>
        <span class="ai-typing-dot"></span>
        <span class="ai-typing-dot"></span>
      </div>
    </div>
  `;
  container.appendChild(loadingEl);
  container.scrollTop = container.scrollHeight;

  sendBtn.disabled = true;
  sendIcon.textContent = '⏳';

  try {
    await resolveActiveApiBase();
    const res = await fetch(`${getApiBase()}/ai/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        history: aiChatHistory.slice(-6),
      }),
    });
    const data = await res.json();
    document.getElementById(loadingId)?.remove();

    if (res.ok && data.status === 'success') {
      appendChatBubble('assistant', data.response, data.latency_ms, data.tool_executed, data.is_live_gemini);
      aiChatHistory.push({ role: 'user', content: message });
      aiChatHistory.push({ role: 'assistant', content: data.response });
    } else {
      appendChatBubble('assistant', `⚠️ ${data.detail || 'Could not process query. Please try again.'}`);
    }
  } catch (_) {
    document.getElementById(loadingId)?.remove();
    appendChatBubble('assistant', '⚠️ Network error: Could not reach the GeoMind AI service.');
  } finally {
    sendBtn.disabled = false;
    sendIcon.textContent = '⚡';
    container.scrollTop = container.scrollHeight;
  }
}

export async function handleAiChatSubmit(e) {
  if (e) e.preventDefault();
  const input = document.getElementById('aiChatInput');
  const message = input.value.trim();
  if (!message) return;
  input.value = '';
  await executeAiChat(message);
}
