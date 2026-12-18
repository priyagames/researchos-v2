import { el, api, fmt, ago, sourceLink, STUDY_LABELS, setConn } from "/static/common.js";

const $ = (id) => document.getElementById(id);
let pollTimer = null;
const openLogs = new Set();

function tile(label, value, sub) {
  return el("div", { class: "card tile" },
    el("div", { class: "label" }, label),
    el("div", { class: "value" }, typeof value === "number" ? fmt(value) : value),
    el("div", { class: "sub" }, sub || " "));
}

function renderStats(s) {
  const st = s.articles_by_status || {}, src = s.articles_by_full_text_source || {};
  const total = Object.values(st).reduce((a, b) => a + b, 0);
  const neo = s.neo4j || {}, m = s.mongo || {};
  $("tiles").replaceChildren(
    tile("Articles", total, `${fmt(st.graphed || 0)} graphed · ${fmt(st.failed || 0)} failed · cap ${fmt(s.max_articles)}`),
    tile("Full text", (src.europepmc || 0) + (src.user_pdf || 0), `${fmt(src.none || 0)} abstract only`),
    tile("Chunks", s.chunks_total || 0, `${fmt(s.chunks_embedded || 0)} embedded`),
    tile("Graph", neo.nodes ?? "—", neo.relationships !== undefined ? `${fmt(neo.relationships)} relationships` : (neo.error || "")),
    tile("Eval questions", s.eval_questions || 0, s.questions_workbook ? s.questions_workbook.name : "not loaded"),
  );
  $("workbook-hint").textContent = s.articles_workbook
    ? `Current: ${s.articles_workbook.name} (uploaded ${ago(s.articles_workbook.uploaded)})`
    : "No workbook uploaded yet; the server falls back to ARTICLES_EXCEL if present.";
  $("storage").replaceChildren(
    el("dt", {}, "MongoDB data"), el("dd", {}, m.data_mb !== undefined ? `${m.data_mb} MB` : "—"),
    el("dt", {}, "MongoDB storage"), el("dd", {}, m.storage_mb !== undefined ? `${m.storage_mb} MB of 512 MB (M0)` : "—"),
    el("dt", {}, "Indexes"), el("dd", {}, m.index_mb !== undefined ? `${m.index_mb} MB` : "—"));
  renderBars(s.articles_by_study_type || {});
}

function renderBars(counts) {
  const rows = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const box = $("bars");
  if (!rows.length) { box.replaceChildren(el("div", { class: "empty" }, "No articles yet.")); return; }
  const max = Math.max(...rows.map(r => r[1]));
  box.replaceChildren(...rows.map(([t, n]) => el("div", { class: "bar-row", "aria-label": `${STUDY_LABELS[t] || t}: ${n}` },
    el("div", { class: "bar-label" }, STUDY_LABELS[t] || t),
    el("div", { class: "bar-track" }, el("div", { class: "bar-fill", style: { width: `${(n / max) * 100}%` } })),
    el("div", { class: "bar-value" }, fmt(n)))));
}

const JOB_NAMES = { corpus_check: "Corpus check", ingest: "Ingestion", eval: "Evaluation", eval_questions: "Load questions" };

async function toggleLog(j, tr) {
  const next = tr.nextElementSibling;
  if (next && next.classList.contains("logrow")) { next.remove(); openLogs.delete(j.id); return; }
  openLogs.add(j.id);
  const full = await api(`/api/ingest/${j.id}`);
  const lines = [...(full.log || [])];
  if (full.error) lines.push(`ERROR ${full.error}`);
  if (full.result) lines.push(JSON.stringify(full.result, null, 2));
  tr.after(el("tr", { class: "logrow" }, el("td", { colspan: "6" }, el("div", { class: "logbox" }, lines.join("\n") || "No log yet."))));
}

function renderJobs({ jobs, busy }) {
  $("jobs-busy").textContent = busy ? "A job is running; this page refreshes every few seconds." : "";
  if (!jobs.length) { $("jobs").replaceChildren(el("tr", {}, el("td", { colspan: "6", class: "empty" }, "No jobs yet."))); return busy; }
  const rows = jobs.map(j => {
    const pct = j.total ? Math.round(((j.done + j.failed) / j.total) * 100) : (j.status === "done" ? 100 : 0);
    const p = j.params || {};
    const extra = j.kind === "ingest" ? ` · ${fmt(p.articles)} articles · ${(p.stages || []).join("+")}` : (p.offline ? " · offline" : "");
    const tr = el("tr", { class: "clickable", title: "Show log", onclick: () => toggleLog(j, tr) },
      el("td", {}, el("strong", {}, JOB_NAMES[j.kind] || j.kind), extra),
      el("td", {}, el("span", { class: `status ${j.status}` }, j.status)),
      el("td", {}, el("div", { class: "progress", role: "progressbar", "aria-valuenow": pct, "aria-valuemin": 0, "aria-valuemax": 100 },
        el("span", { style: { width: `${pct}%` } })), el("div", { class: "hint" }, `${fmt(j.done)}${j.total ? ` / ${fmt(j.total)}` : ""}`)),
      el("td", { class: "num" }, fmt(j.failed)),
      el("td", {}, ago(j.started_at || j.created_at)),
      el("td", {}, el("div", { class: "logline" }, j.error || (j.recent_log || []).slice(-1)[0] || "")));
    return tr;
  });
  $("jobs").replaceChildren(...rows);
  jobs.forEach((j, i) => { if (openLogs.has(j.id)) { openLogs.delete(j.id); toggleLog(j, rows[i]); } });
  return busy || jobs.some(j => j.status === "running" || j.status === "queued");
}

async function loadDocs() {
  const params = new URLSearchParams({ limit: "100" });
  if ($("doc-q").value.trim()) params.set("q", $("doc-q").value.trim());
  if ($("doc-status").value) params.set("status", $("doc-status").value);
  const { total, items } = await api(`/api/articles?${params}`);
  $("docs-count").textContent = `${fmt(items.length)} of ${fmt(total)} shown`;
  if (!items.length) { $("docs").replaceChildren(el("tr", {}, el("td", { colspan: "10", class: "empty" }, "No articles match."))); return; }
  $("docs").replaceChildren(...items.map(d => el("tr", {},
    el("td", { class: "num" }, d.source_row ?? "—"),
    el("td", { class: "key" }, sourceLink(d._id)),
    el("td", { class: "title" }, d.title || "—", d.journal ? el("div", { class: "hint" }, d.journal) : null),
    el("td", {}, d.year || "—"),
    el("td", {}, el("span", { class: `tag ${d.full_text_available ? "" : "abstract"}` },
      d.full_text_available ? (d.full_text_source === "user_pdf" ? "PDF" : "Full text") : "Abstract only")),
    el("td", {}, (d.study_types || []).map(t => el("span", { class: "tag" }, STUDY_LABELS[t] || t))),
    el("td", {}, (d.question_ids || []).join(", ")),
    el("td", {}, el("span", { class: `status ${d.ingest_status}`, title: d.error || "" }, d.ingest_status)),
    el("td", { class: "num" }, fmt((d.graph_stats || {}).studies || 0)),
    el("td", { class: "num" }, fmt((d.graph_stats || {}).relations || 0)))));
}

async function refresh() {
  clearTimeout(pollTimer);
  let busy = false;
  try {
    const [stats, jobs] = await Promise.all([api("/api/stats"), api("/api/ingest")]);
    renderStats(stats);
    busy = renderJobs(jobs);
    await loadDocs();
    setConn(true);
  } catch (e) { setConn(false); }
  pollTimer = setTimeout(refresh, busy ? 3000 : 15000);
}

async function action(btn, msgEl, fn) {
  btn.disabled = true; msgEl.className = "msg"; msgEl.textContent = "Submitting…";
  try { const r = await fn(); msgEl.textContent = r.job_id ? `Job queued.` : (r.message || "Done."); refresh(); }
  catch (e) { msgEl.className = "msg err"; msgEl.textContent = e.message; }
  finally { btn.disabled = false; }
}

$("upload-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = ev.target.querySelector("button"), msg = $("upload-msg");
  await action(btn, msg, async () => {
    const r = await api("/api/uploads/articles", { method: "POST", form: new FormData(ev.target) });
    const map = Object.entries(r.mapping).map(([k, v]) => `${k} ← ${v.join(" / ")}`).join("; ");
    return { message: `Read sheet “${r.sheet}”: ${fmt(r.rows)} rows. Columns: ${map}` };
  });
});
// ---------- your own PDFs ----------
const money = (v) => (v === null || v === undefined ? "price not set" : `~$${v < 0.01 ? v.toFixed(4) : v.toFixed(2)}`);

async function loadDocuments() {
  try {
    const { documents } = await api("/api/documents");
    const box = $("doc-list");
    if (!documents.length) { box.replaceChildren(el("p", { class: "hint" }, "No PDFs uploaded yet.")); return; }
    box.replaceChildren(
      el("p", { class: "hint" }, `${documents.length} document${documents.length === 1 ? "" : "s"}`),
      ...documents.map(d => el("div", { class: "row pdf-row" },
        el("span", {}, d.title || d.name),
        el("span", { class: "hint" }, `${d.doc_id.startsWith("doc_") ? d.doc_id + " (no PMID found)"
          : (d.doc_id.startsWith("PMC") ? "" : "PMID ") + d.doc_id} · ${d.name} · ${fmt(d.chunks)} chunks`),
        el("span", { class: d.status === "failed" ? "tag err" : "tag", title: d.error || "" }, d.status),
        el("button", { type: "button", class: "link", title: "Delete this document everywhere (MongoDB, embeddings, graph)",
          onclick: async (ev) => {
            if (!confirm(`Delete “${d.title || d.name}” from MongoDB, the embedding cache and Neo4j?`)) return;
            ev.target.disabled = true;
            try { await api(`/api/documents/${d.doc_id}`, { method: "DELETE" }); }
            catch (e) { $("doc-msg").className = "msg err"; $("doc-msg").textContent = e.message; }
            loadDocuments(); refresh();
          } }, "×"))));
  } catch { /* listing is optional */ }
}

$("doc-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = ev.target.querySelector("button"), msg = $("doc-msg");
  await action(btn, msg, async () => {
    const r = await api("/api/uploads/documents", { method: "POST", form: new FormData(ev.target) });
    const ok = r.results.filter(x => x.ok), bad = r.results.filter(x => !x.ok);
    const withPmid = ok.filter(x => x.pmid).length;
    const parts = [`${ok.length} PDF${ok.length === 1 ? "" : "s"} stored (${withPmid} matched to a PMID), `
      + `estimated ${money(r.estimated_cost_usd)} to ingest`];
    if (r.job_id) parts.push("ingestion job started (see Jobs below)");
    if (bad.length) parts.push(`${bad.length} skipped: ` + bad.map(b => `${b.name} (${b.reason})`).join("; "));
    ev.target.reset();
    loadDocuments();
    return { message: parts.join(" · ") };
  });
});

let pdfPmids = [];

async function loadPdfs() {
  try {
    const r = await api("/api/pdfs");
    const box = $("pdf-list");
    pdfPmids = [...new Set(r.pdfs.map(p => p.pmid))];
    $("pdf-ingest-btn").disabled = pdfPmids.length === 0;
    $("pdf-ingest-btn").textContent = pdfPmids.length
      ? `Ingest ${pdfPmids.length} PDF article${pdfPmids.length === 1 ? "" : "s"}`
      : "Ingest PDF articles";
    if (!r.pdfs.length) { box.replaceChildren(); return; }
    const rows = r.pdfs.map(p => el("div", { class: "row pdf-row" },
      el("span", {}, `PMID ${p.pmid}`),
      el("span", { class: "hint" }, `${p.name || ""}${p.source === "uploaded" ? "" : " · pdfs folder"}`),
      p.already_from_pdf ? el("span", { class: "tag" }, "already ingested") : null,
      p.in_corpus ? null : el("span", { class: "tag" }, "not in corpus yet"),
      p.source === "uploaded"
        ? el("button", { type: "button", class: "link", title: "Remove this PDF",
            onclick: async () => { await api(`/api/pdfs/${p.pmid}`, { method: "DELETE" }); loadPdfs(); } }, "×")
        : null));
    const done = r.pdfs.filter(p => p.already_from_pdf).length;
    box.replaceChildren(
      el("p", { class: "hint" }, `${r.pdfs.length} article${r.pdfs.length === 1 ? "" : "s"} with a PDF`
        + (done ? ` · ${done} already ingested from its PDF` : "")),
      ...rows);
  } catch { /* listing is optional */ }
}

$("pdf-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = ev.target.querySelector("button"), msg = $("pdf-msg");
  await action(btn, msg, async () => {
    const r = await api("/api/uploads/pdfs", { method: "POST", form: new FormData(ev.target) });
    const ok = r.results.filter(x => x.ok), bad = r.results.filter(x => !x.ok);
    const already = ok.filter(x => x.already_full_text).length;
    const parts = [`${ok.length} PDF${ok.length === 1 ? "" : "s"} stored`];
    if (already) parts.push(`${already} already have Europe PMC full text, so the PDF will not be used`);
    if (bad.length) parts.push(`${bad.length} skipped: ` + bad.map(b => `${b.name} (${b.reason})`).join("; "));
    parts.push("run ingestion below with Force on to turn them into chunks and embeddings");
    ev.target.reset();
    loadPdfs();
    return { message: parts.join(" · ") };
  });
});

$("pdf-ingest-btn").addEventListener("click", () => {
  if (!pdfPmids.length) return;
  action($("pdf-ingest-btn"), $("pdf-msg"), () => api("/api/ingest", { method: "POST", body: {
    pmids: pdfPmids, force: true, allow_over_cap: true, stages: ["parse", "embed", "graph"] } }));
});

$("check-btn").addEventListener("click", () => action($("check-btn"), $("check-msg"),
  () => api("/api/corpus-check", { method: "POST", body: { offline: $("check-offline").checked } })));
$("ingest-btn").addEventListener("click", () => {
  const stages = ["parse", "embed", "graph"].filter(s => $(`st-${s}`).checked);
  action($("ingest-btn"), $("ingest-msg"), () => api("/api/ingest", { method: "POST", body: {
    stages, force: $("ing-force").checked, limit: Number($("ing-limit").value || 0) } }));
});
loadPdfs();
loadDocuments();
setInterval(loadDocuments, 10000);
let qTimer;
$("doc-q").addEventListener("input", () => { clearTimeout(qTimer); qTimer = setTimeout(loadDocs, 250); });
$("doc-status").addEventListener("change", loadDocs);
refresh();
