/**
 * GeoMind AI — Direct API Base Resolution & Backend Health Monitor
 */

export const PROD_RENDER_API = 'https://geomind-ai-rh57.onrender.com';
export const isHostedProd = ['geomind---ai.web.app', 'geomind---ai.firebaseapp.com'].includes(window.location.hostname);
const isLocalFileOrPreview = (
  window.location.protocol === 'file:' ||
  ['5500', '3000', '5173'].includes(window.location.port)
);

let activeApiBase = isHostedProd ? PROD_RENDER_API : (isLocalFileOrPreview ? 'http://127.0.0.1:8000' : '');

const CANDIDATE_API_BASES = isHostedProd
  ? [PROD_RENDER_API]
  : [activeApiBase, '', 'http://127.0.0.1:8000', 'http://localhost:8000', 'http://127.0.0.1:8080', 'http://localhost:8080']
      .filter((v, i, a) => v !== undefined && a.indexOf(v) === i);

export function getApiBase() {
  return activeApiBase;
}

export async function resolveActiveApiBase() {
  if (isHostedProd) {
    activeApiBase = PROD_RENDER_API;
    return activeApiBase;
  }
  for (const candidate of CANDIDATE_API_BASES) {
    try {
      const resp = await fetch(`${candidate}/health`, { signal: AbortSignal.timeout(1500) });
      if (resp.ok) {
        activeApiBase = candidate;
        return candidate;
      }
    } catch (_) {
      // Probe next candidate
    }
  }
  return activeApiBase;
}

export async function checkBackendHealth(onHealthy) {
  const dot = document.getElementById('backendStatusDot');
  const text = document.getElementById('backendStatusText');
  if (isHostedProd && text) {
    text.textContent = 'Connecting to Cloud AI Backend...';
  }
  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${activeApiBase}/health`, {
      signal: AbortSignal.timeout(isHostedProd ? 45000 : 3000),
    });
    if (!resp.ok) throw new Error('Degraded');

    if (dot) {
      dot.style.background = '#10b981';
      dot.style.boxShadow = '0 0 8px #10b981';
    }
    if (text) {
      text.textContent = isHostedProd ? 'GeoMind Cloud API Connected' : 'GeoMind API Connected';
    }
    if (typeof onHealthy === 'function') onHealthy();
  } catch (_) {
    if (dot) {
      dot.style.background = '#ef4444';
      dot.style.boxShadow = '0 0 8px #ef4444';
    }
    if (text) {
      text.textContent = '';
      if (isHostedProd) {
        text.appendChild(document.createTextNode('Cloud API waking up — '));
        const retryBtn = document.createElement('span');
        retryBtn.textContent = 'Retry';
        retryBtn.style.cssText = 'color:#60a5fa; text-decoration:underline; cursor:pointer; font-weight:600;';
        retryBtn.addEventListener('click', () => checkBackendHealth(onHealthy));
        text.appendChild(retryBtn);
      } else {
        text.textContent = 'Backend Offline — Run: python main.py';
      }
    }
  }
}
