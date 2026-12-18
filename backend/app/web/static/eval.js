import { el, api, ago, setConn } from "/static/common.js";

const $ = (id) => document.getElementById(id);
// LangSmith experiment link (only https URLs are rendered as links)
const lsLink = (u) => (typeof u === "string" && u.startsWith("https://")
  ? [" · ", el("a", { href: u, target: "_blank", rel: "noopener noreferrer" }, "LangSmith")] : null);
const pct = (v) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)}%`);

async function refresh() {
  try {
    const runs = await api("/api/eval/runs");
    $("runs").replaceChildren(...(runs.length ? runs.map(r => {
      const a = r.aggregate || {};
      return el("tr", {}, el("td", {}, ago(r.created_at)), el("td", {}, a.questions ?? "—"),
        el("td", { class: "num" }, pct(a["recall@10_post_rerank"])), el("td", { class: "num" }, pct(a["recall@10_no_graph"])),
        el("td", { class: "num" }, pct(a.golden_coverage_answer)), el("td", { class: "num" }, pct(a.citation_validity)), el("td", { class: "num" }, a.latency_s ?? "—"),
        el("td", {}, r.report ? el("a", { href: `/api/reports/${r.report}` }, r.report) : "—",
          lsLink((r.meta || {}).langsmith_experiment)));
    }) : [el("tr", {}, el("td", { colspan: "8", class: "empty" }, "No runs yet."))]));
    const a = (runs[0] || {}).aggregate || {};
    $("latest").replaceChildren(...Object.entries(a).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, String(v ?? "—"))]));
    setConn(true);
  } catch (e) { setConn(false); }
}

async function act(btn, msg, fn, text) {
  btn.disabled = true; msg.className = "msg"; msg.textContent = "Submitting…";
  try { const r = await fn(); msg.textContent = text(r); }
  catch (e) { msg.className = "msg err"; msg.textContent = e.message; }
  finally { btn.disabled = false; }
}

$("q-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  act(ev.target.querySelector("button[type=submit]"), $("q-msg"),
    () => api("/api/uploads/questions", { method: "POST", form: new FormData(ev.target) }),
    (r) => `Read sheet “${r.sheet}”: ${r.rows} questions. Now load them into MongoDB.`);
});
$("g-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  act(ev.target.querySelector("button[type=submit]"), $("g-msg"),
    () => api("/api/uploads/golden", { method: "POST", form: new FormData(ev.target) }),
    (r) => `Read ${r.rows} expected answers. Now click "Load into MongoDB".`);
});
$("load-btn").addEventListener("click", () => act($("load-btn"), $("q-msg"),
  () => api("/api/eval/questions", { method: "POST" }), () => "Loading questions; see Jobs on the Ingestion page."));
$("run-btn").addEventListener("click", () => act($("run-btn"), $("run-msg"),
  () => api("/api/eval/run", { method: "POST" }), () => "Evaluation queued; progress is on the Ingestion page under Jobs."));
refresh();
setInterval(refresh, 20000);
