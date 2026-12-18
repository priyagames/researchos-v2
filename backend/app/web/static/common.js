// Shared helpers. All rendering goes through el()/text nodes: never innerHTML with data.
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(node.style, v); // CSSOM: allowed under the strict CSP, unlike style=""
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export async function api(path, { method = "GET", body, form, timeoutMs = 300000 } = {}) {
  const headers = { "X-ROS-Request": "1" };
  let payload;
  if (form) payload = form;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(path, { method, headers, body: payload, credentials: "same-origin", signal: ctrl.signal });
  } catch (e) {
    throw new Error(e.name === "AbortError"
      ? `No response after ${Math.round(timeoutMs / 1000)} s. Check the server log; reranking on a slow CPU is the usual cause.`
      : "Could not reach the server. Is it running?");
  } finally { clearTimeout(timer); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    const msg = Array.isArray(d) ? d.map(x => x.msg).join("; ") : (d || res.statusText);
    throw new Error(msg);
  }
  return data;
}

export const fmt = (n) => (n ?? 0).toLocaleString();

export function ago(iso) {
  if (!iso) return "—";
  if (typeof iso === "string" && !/(Z|[+-]\d\d:?\d\d)$/.test(iso)) iso += "Z";  // Mongo returns UTC without an offset
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return `${Math.max(0, Math.round(s))}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return new Date(iso).toLocaleDateString();
}

// Link a citation like "PMID:123 §Results" (or a bare PMID / PMCID) to its record.
export function sourceLink(key, cls = "") {
  const m = /^PMID:\s*(\d+)(?:\s*§\s*(.+))?$/.exec(key.trim());
  if (m) {
    return el("a", { href: `https://pubmed.ncbi.nlm.nih.gov/${m[1]}/`, target: "_blank", rel: "noopener noreferrer", class: cls,
                     title: m[2] ? `PMID ${m[1]}, ${m[2]}` : `PMID ${m[1]}` }, key.trim());
  }
  if (/^PMC\d+$/.test(key)) {
    return el("a", { href: `https://europepmc.org/article/PMC/${key}`, target: "_blank", rel: "noopener noreferrer", class: cls }, key);
  }
  if (/^\d+$/.test(key)) {
    return el("a", { href: `https://pubmed.ncbi.nlm.nih.gov/${key}/`, target: "_blank", rel: "noopener noreferrer", class: cls }, key);
  }
  return el("span", { class: cls }, key);
}

export const STUDY_LABELS = {
  human: "Human", animal: "Animal", ex_vivo: "Ex vivo", in_vitro: "In vitro", review: "Review", other: "Other",
};

export const STATUS_LABELS = {
  pending: "pending", parsed: "parsed", embedded: "embedded", graphed: "graphed", failed: "failed",
};

export function setConn(ok) {
  const d = document.querySelector(".conn .dot"), t = document.querySelector(".conn span:last-child");
  if (!d) return;
  d.classList.toggle("live", ok);
  t.textContent = ok ? "connected" : "offline";
}
