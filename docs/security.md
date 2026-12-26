# Security Architecture & Controls

This document details the application, API, frontend, and cloud security controls implemented across **GeoMind AI**.

---

## 1. Security Controls Overview

| Layer | Control | Implementation |
|---|---|---|
| **HTTP Transport & Browser Hardening** | `SecurityHeadersMiddleware` & `firebase.json` headers | Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and restrictive `Permissions-Policy` |
| **CORS Origin Restriction** | Explicit allowlist | `CORS_ORIGINS` restricts origins in production (Firebase Hosting domains + configured localhost origins) and limits allowed headers/methods |
| **Rate Limiting (DoS / Quota Protection)** | `slowapi` per-IP limiter | Limits `/predict` (`60/min`), `/predict/compare` (`20/min`), `/ai/chat` (`30/min`), `/ai/explain` (`40/min`), `/ai/scenario` (`30/min`), `/ai/report` (`20/min`), and `/storage/*` (`10–30/min`) |
| **Administrative Endpoint Guard** | Constant-time `X-API-Key` check | `require_admin_api_key` compares `X-API-Key` via `hmac.compare_digest()` when `ADMIN_API_KEY` is configured, protecting `POST /storage/sync-models` and `POST /storage/export-predictions` |
| **Path Traversal Prevention** | `validate_safe_subpath()` | Rejects null bytes, `.` / `..` segments, and verifies `candidate.resolve().is_relative_to(root.resolve())` on all storage writes and `/storage/download/*` lookups |
| **Sanitized Error Responses** | Global exception handlers | Unhandled exceptions return standardized `ErrorResponse` (`status`, `message`, `detail`) with internal stack traces logged server-side only |
| **Frontend XSS Mitigation** | Centralized `escapeHtml()` | `frontend/js/markdown.js` escapes `<`, `>`, `&`, `"`, `'` before Markdown conversion and across all dynamic HTML template interpolations (`storage.js`, `shap.js`, `compare.js`, `predict.js`, `assistant.js`), plus zero inline HTML `onclick`/`onsubmit` handlers |
| **Cloud Storage Rules** | Least-privilege `storage.rules` | Public reads limited to `/models/**`; writes to `/models/**`, `/exports/**`, `/reports/**` require `request.auth != null`; all other paths denied by default |
| **Secret Management** | `.gitignore` + `.env.example` | `.env`, `*serviceAccount*.json`, and `firebase-adminsdk*.json` are gitignored and never exposed to frontend JS bundles |

---

## 2. Administrative Guard Configuration

Mutating storage actions (`POST /storage/sync-models`, `POST /storage/export-predictions`):
- **Open Demo Mode (default when `ADMIN_API_KEY` is empty):** Allowed with strict `slowapi` rate limiting (`10/min` and `15/min`).
- **Locked Production Mode (when `ADMIN_API_KEY` is set in environment):** Requests without matching `X-API-Key` header fail with `401 Unauthorized` (missing) or `403 Forbidden` (invalid).
