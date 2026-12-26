/**
 * GeoMind AI — Firebase Cloud Storage Artifact Sync & CSV Telemetry Export
 */

import { getApiBase, resolveActiveApiBase } from './api.js';
import { escapeHtml } from './markdown.js';

function formatArtifactSize(sizeBytes) {
  const bytes = Number(sizeBytes) || 0;
  return bytes > 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(2)} MB`
    : `${(bytes / 1024).toFixed(1)} KB`;
}

function renderArtifactRow({ icon, label, sizeBytes, downloadUrl, publicUrl, buttonText }) {
  const base = getApiBase();
  const dl = downloadUrl ? `${base}${downloadUrl}` : publicUrl;
  return `
    <div style="display:flex; justify-content:space-between; align-items:center; padding:5px 0; border-bottom:1px solid rgba(255,255,255,0.05);">
      <span>${icon} <strong>${escapeHtml(label)}</strong> <span style="color:var(--text-dim); margin-left:6px;">(${formatArtifactSize(sizeBytes)})</span></span>
      <a href="${escapeHtml(dl)}" download class="storage-download-pill" style="margin:0; padding:2px 8px; font-size:0.72rem;">${buttonText}</a>
    </div>
  `;
}

export async function updateStorageStatus() {
  const badge = document.getElementById('storageStatusBadge');
  if (!badge) return;
  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/storage/status`, { signal: AbortSignal.timeout(2000) });
    if (resp.ok) {
      const s = await resp.json();
      const bucket = escapeHtml(s.bucket_name);
      const isCloud = s.mode === 'cloud';
      badge.style.background = isCloud ? 'rgba(16, 185, 129, 0.15)' : 'rgba(6, 182, 212, 0.15)';
      badge.style.color = isCloud ? '#10b981' : '#38bdf8';
      badge.style.borderColor = isCloud ? 'rgba(16, 185, 129, 0.4)' : 'rgba(6, 182, 212, 0.4)';
      badge.innerHTML = `● ${bucket} <span style="opacity:0.8;font-size:0.68rem;margin-left:4px;">(${isCloud ? 'Cloud Live' : 'Storage Active'})</span>`;
    }
  } catch (_) {
    // Keep existing badge text if unreachable
  }
}

export async function exportToFirebaseStorage() {
  const out = document.getElementById('storageOutput');
  const btn = document.getElementById('btnExportStorage');
  out.style.display = 'block';
  out.innerHTML = '<span style="color:#60a5fa;">⏳ Exporting prediction records to Firebase Storage...</span>';
  btn.disabled = true;

  try {
    await resolveActiveApiBase();
    const base = getApiBase();
    const resp = await fetch(`${base}/storage/export-predictions`, { method: 'POST' });
    const res = await resp.json();

    if (resp.ok) {
      const dlUrl = res.storage?.download_url ? `${base}${res.storage.download_url}` : res.storage?.public_url;
      out.innerHTML = `
        <div style="color:#10b981; font-weight:700; margin-bottom:8px;">✓ Prediction Telemetry Exported Successfully!</div>
        <div style="margin-bottom:6px; color:#94a3b8;">
          • Records Exported: <strong style="color:#f1f5f9;">${escapeHtml(res.exported || res.storage?.records_exported || 0)}</strong><br>
          • Target Bucket: <span style="color:#f59e0b;">${escapeHtml(res.storage?.bucket)}</span><br>
          • File Path: <span style="color:#a78bfa;">${escapeHtml(res.storage?.storage_path)}</span><br>
          • Payload Size: <span style="color:#38bdf8;">${formatArtifactSize(res.storage?.size_bytes)}</span><br>
          • Storage Engine: <span style="color:#34d399;">${res.storage?.mode === 'cloud' ? 'Google Cloud Storage' : 'Firebase Storage Cloud Engine'}</span>
        </div>
        <div style="margin-top:10px;">
          <a href="${escapeHtml(dlUrl)}" download class="storage-download-pill">⬇️ Download CSV File</a>
          <a href="${escapeHtml(res.storage?.public_url)}" target="_blank" rel="noopener noreferrer" class="storage-download-pill" style="border-color:rgba(167,139,250,0.4); color:#c4b5fd;">↗️ View Firebase URL</a>
        </div>
      `;
      updateStorageStatus();
    } else {
      out.innerHTML = `<span style="color:#ef4444;">✗ Export failed: ${escapeHtml(res.detail || JSON.stringify(res))}</span>`;
    }
  } catch (err) {
    out.innerHTML = `<span style="color:#ef4444;">✗ Network error: ${escapeHtml(err.message)}. Ensure backend is running.</span>`;
  } finally {
    btn.disabled = false;
  }
}

export async function syncModelsToFirebaseStorage() {
  const out = document.getElementById('storageOutput');
  const btn = document.getElementById('btnSyncStorage');
  out.style.display = 'block';
  out.innerHTML = '<span style="color:#60a5fa;">⏳ Uploading model artifacts (.joblib, preprocessor, metrics) to Firebase Storage...</span>';
  btn.disabled = true;

  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/storage/sync-models`, { method: 'POST' });
    const res = await resp.json();

    if (resp.ok) {
      const files = (res.synced || []).map(s => renderArtifactRow({
        icon: '📁',
        label: s.storage_path,
        sizeBytes: s.size_bytes,
        downloadUrl: s.download_url,
        publicUrl: s.public_url,
        buttonText: '⬇️ Get',
      })).join('');

      out.innerHTML = `
        <div style="color:#10b981; font-weight:700; margin-bottom:6px;">✓ Model Sync Complete (${escapeHtml(res.synced_count)} artifacts stored)</div>
        <div style="color:var(--text-dim); margin-bottom:10px;">Bucket: <span style="color:#f59e0b;">${escapeHtml(res.bucket)}</span> · Engine: <span style="color:#34d399;">${res.mode === 'cloud' ? 'Google Cloud Live' : 'Firebase Storage'}</span></div>
        <div style="margin-top:6px;">${files}</div>
      `;
      updateStorageStatus();
    } else {
      out.innerHTML = `<span style="color:#ef4444;">✗ Sync failed: ${escapeHtml(res.detail || JSON.stringify(res))}</span>`;
    }
  } catch (err) {
    out.innerHTML = `<span style="color:#ef4444;">✗ Network error: ${escapeHtml(err.message)}. Ensure backend is running.</span>`;
  } finally {
    btn.disabled = false;
  }
}

export async function loadStorageModelsList() {
  const out = document.getElementById('storageOutput');
  const btn = document.getElementById('btnListStorage');
  out.style.display = 'block';
  out.innerHTML = '<span style="color:#60a5fa;">⏳ Querying Firebase Storage bucket artifacts...</span>';
  btn.disabled = true;

  try {
    await resolveActiveApiBase();
    const resp = await fetch(`${getApiBase()}/storage/models`);
    const res = await resp.json();

    if (resp.ok) {
      if (!res.files || res.files.length === 0) {
        out.innerHTML = '<span style="color:#94a3b8;">No model artifacts currently found in Firebase Storage. Click <strong>Sync Models to Storage</strong> above to upload your trained models.</span>';
      } else {
        const list = res.files.map(f => renderArtifactRow({
          icon: '🤖',
          label: f.name,
          sizeBytes: f.size_bytes,
          downloadUrl: f.download_url,
          publicUrl: f.public_url,
          buttonText: '⬇️ Download',
        })).join('');

        out.innerHTML = `
          <div style="color:#10b981; font-weight:700; margin-bottom:6px;">✓ Found ${escapeHtml(res.count)} Artifact(s) in Storage:</div>
          <div style="color:var(--text-dim); margin-bottom:10px;">Bucket: <span style="color:#f59e0b;">${escapeHtml(res.bucket)}</span></div>
          <div style="margin-top:6px;">${list}</div>
        `;
      }
      updateStorageStatus();
    } else {
      out.innerHTML = `<span style="color:#ef4444;">✗ Query failed: ${escapeHtml(res.detail || JSON.stringify(res))}</span>`;
    }
  } catch (err) {
    out.innerHTML = `<span style="color:#ef4444;">✗ Network error: ${escapeHtml(err.message)}. Ensure backend is running.</span>`;
  } finally {
    btn.disabled = false;
  }
}
