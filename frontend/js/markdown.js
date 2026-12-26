/**
 * GeoMind AI — XSS-Safe HTML Escaping & Markdown Renderer
 */

export function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(
      /`([^`]+)`/g,
      '<code style="background:rgba(255,255,255,0.08); padding:2px 6px; border-radius:4px; font-family:\'JetBrains Mono\', monospace; font-size:0.85em; color:#38bdf8;">$1</code>'
    )
    .replace(/\*\*([^*]+)\*\*/g, '<strong style="color:#f8fafc;">$1</strong>')
    .replace(/\*([^*]+)\*/g, '<em>$1</em>');
}

export function formatMarkdownToHtml(rawText) {
  const escaped = escapeHtml(rawText || '');
  const lines = escaped.split('\n');
  let html = '';
  let inUl = false;
  let inOl = false;
  let tableRows = [];

  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows.filter(r => !/^\|[\s\-:|]+\|$/.test(r.trim()));
    if (rows.length) {
      html += '<div style="overflow-x:auto; margin:8px 0;"><table style="width:100%; border-collapse:collapse; font-size:0.84rem;">';
      rows.forEach((r, idx) => {
        const cells = r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
        const tag = idx === 0 ? 'th' : 'td';
        const style = idx === 0
          ? 'text-align:left; padding:6px 10px; border-bottom:1px solid rgba(255,255,255,0.18); color:#c4b5fd; font-weight:700;'
          : 'padding:6px 10px; border-bottom:1px solid rgba(255,255,255,0.06); color:#e2e8f0;';
        html += '<tr>' + cells.map(c => `<${tag} style="${style}">${formatInlineMarkdown(c)}</${tag}>`).join('') + '</tr>';
      });
      html += '</table></div>';
    }
    tableRows = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (line.startsWith('|') && line.endsWith('|')) {
      closeLists();
      tableRows.push(line);
      continue;
    }
    flushTable();

    if (!line) {
      closeLists();
      html += '<div style="height:6px;"></div>';
      continue;
    }
    if (/^---+$/.test(line)) {
      closeLists();
      html += '<hr style="border:none; border-top:1px solid rgba(255,255,255,0.1); margin:8px 0;"/>';
      continue;
    }
    if (line.startsWith('#### ')) {
      closeLists();
      html += `<div style="font-weight:700; font-size:0.9rem; color:#38bdf8; margin:10px 0 4px 0;">${formatInlineMarkdown(line.slice(5))}</div>`;
      continue;
    }
    if (line.startsWith('### ')) {
      closeLists();
      html += `<div style="font-weight:800; font-size:1.02rem; color:#c4b5fd; margin:4px 0 6px 0;">${formatInlineMarkdown(line.slice(4))}</div>`;
      continue;
    }
    if (line.startsWith('# ')) {
      closeLists();
      html += `<div style="font-weight:800; font-size:1.1rem; color:#ffffff; margin:4px 0 8px 0;">${formatInlineMarkdown(line.slice(2))}</div>`;
      continue;
    }
    const ulMatch = line.match(/^[-*•]\s+(.*)$/);
    if (ulMatch) {
      if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) {
        html += '<ul style="margin:4px 0 6px 0; padding-left:18px; display:flex; flex-direction:column; gap:4px;">';
        inUl = true;
      }
      html += `<li style="line-height:1.55;">${formatInlineMarkdown(ulMatch[1])}</li>`;
      continue;
    }
    const olMatch = line.match(/^\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) {
        html += '<ol style="margin:4px 0 6px 0; padding-left:20px; display:flex; flex-direction:column; gap:4px;">';
        inOl = true;
      }
      html += `<li style="line-height:1.55;">${formatInlineMarkdown(olMatch[1])}</li>`;
      continue;
    }

    closeLists();
    html += `<div style="line-height:1.6; margin-bottom:4px;">${formatInlineMarkdown(line)}</div>`;
  }

  flushTable();
  closeLists();
  return html;
}
