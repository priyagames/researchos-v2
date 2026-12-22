import { el, api, ago, sourceLink, STUDY_LABELS, setConn } from "/static/common.js";

const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "What is the role of TGF-β signaling in cardiac fibrosis and vascular remodeling?",
  "What is the role of BMPR2 signaling in pulmonary vascular remodeling?",
  "Which genes are most strongly associated with the development of heart failure?",
];
const DIR = { increase: "↑", decrease: "↓", no_change: "→", mixed: "↕", not_stated: "" };
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// Conversation state: the open thread and its turns (answers as returned by the API).
let convId = null;
let turns = [];
let selected = -1;

// Inline markdown subset (headings, bullets, paragraphs) rendered with DOM nodes only; citations become links.
function inline(parent, text) {
  const re = /\[(PMID:[^\]]+)\]/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    parent.append(text.slice(last, m.index).replace(/\*\*/g, ""));
    m[1].split(/\s*;\s*/).forEach((k, i) => { if (i) parent.append(" "); parent.append(sourceLink(k, "cite")); });
    last = m.index + m[0].length;
  }
  parent.append(text.slice(last).replace(/\*\*/g, ""));
}

function renderAnswer(box, md) {
  box.replaceChildren();
  let list = null;
  for (const raw of (md || "").split("\n")) {
    const line = raw.trim();
    if (!line) { list = null; continue; }
    const h = /^#{1,4}\s+(.*)$/.exec(line);
    if (h) { list = null; box.append(el("h3", {}, h[1].replace(/\*\*/g, ""))); continue; }
    const b = /^[-*•]\s+(.*)$/.exec(line);
    if (b) { if (!list) { list = el("ul"); box.append(list); } const li = el("li"); inline(li, b[1]); list.append(li); continue; }
    list = null;
    const p = el("p"); inline(p, line); box.append(p);
  }
}

// ---------- tokens and cost per question ----------
const STEP_LABELS = { question_scope: "Off-topic check", question_entities: "Graph lookup (entities)",
  rewrite_followup: "Follow-up rewrite", embed_query: "Question embedding", embed_document: "Embedding",
  rerank_scores: "Rerank", answer: "Answer" };
const usd = (v) => (v == null ? "—" : v === 0 ? "$0" : v < 0.01 ? `$${v.toFixed(5)}` : `$${v.toFixed(4)}`);
const num = (n) => (n ?? 0).toLocaleString();

function usageView(u, note) {
  if (!u) return null;
  const steps = Object.entries(u.steps || {});
  const summary = `${num(u.input_tokens)} in / ${num(u.output_tokens)} out tokens · ${plural(u.calls, "call")} · ${usd(u.cost_usd)}`
    + (note ? ` ${note}` : "");
  if (!steps.length) return el("div", { class: "meta usage" }, el("span", {}, summary));
  return el("details", { class: "usage" }, el("summary", { class: "meta" }, el("span", {}, summary)),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Step"), el("th", {}, "Model"), el("th", { class: "num" }, "Calls"),
      el("th", { class: "num" }, "Input tokens"), el("th", { class: "num" }, "Output tokens"), el("th", { class: "num" }, "Cost"))),
    el("tbody", {}, ...steps.map(([k, v]) => el("tr", {}, el("td", {}, STEP_LABELS[k] || k), el("td", {}, v.model),
      el("td", { class: "num" }, v.calls), el("td", { class: "num" }, num(v.input_tokens)),
      el("td", { class: "num" }, num(v.output_tokens)), el("td", { class: "num" }, usd(v.cost_usd)))))));
}

// The qualifiers a finding carries. "unstated" is left out rather than shown: the point of the field is that the
// article did not state it, and printing the word for every blank buries the ones that are filled in.
const TIER_LABELS = {
  meta_analysis: "meta-analysis", controlled_trial: "controlled trial", single_arm: "single-arm",
  observational: "observational", case_report: "case report", replicated_preclinical: "replicated preclinical",
  single_preclinical: "single preclinical",
};

function scopeText(r) {
  const said = v => v && v !== "unstated" ? v : null;
  const bits = [[said(r.system), said(r.population)].filter(Boolean).join(", "),
    said(r.n) ? `n=${r.n}` : null,
    [said(r.direction), said(r.magnitude)].filter(Boolean).join(" "),
    said(r.certainty) ? TIER_LABELS[r.certainty] || r.certainty : null];
  return bits.filter(Boolean).join(" · ");
}

// ---------- direct vs indirect evidence, one row per finding ----------
function evidenceView(a) {
  const rows = a.evidence_table || [];
  if (!rows.length) return null;
  const sum = a.evidence_summary || {};
  const head = `Evidence: ${sum.direct || 0} direct · ${sum.indirect || 0} indirect`;
  return el("details", { class: "evidence", open: true },
    el("summary", { class: "meta" }, el("span", {}, head)),
    el("div", { class: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "Finding"), el("th", {}, "Study type"), el("th", {}, "Scope"),
        el("th", {}, "Evidence"), el("th", {}, "Why"), el("th", {}, "Source"))),
      el("tbody", {}, ...rows.map(r => el("tr", {},
        el("td", { class: "title" }, r.finding),
        el("td", {}, STUDY_LABELS[r.study_type] || r.study_type),
        el("td", { class: "hint" }, scopeText(r)),
        el("td", {}, el("span", { class: `tag ev-${r.evidence}` }, r.evidence === "direct" ? "Direct" : "Indirect")),
        el("td", { class: "hint" }, r.basis || ""),
        el("td", { class: "key" }, sourceLink(`PMID:${r.pmid}`), r.section ? ` §${r.section}` : "")))))));
}

function answerUsage(a) {
  if (a.cached) return a.original_usage ? usageView(a.original_usage, "(original answer; this view cost $0)")
    : el("div", { class: "meta usage" }, el("span", {}, "Served from history · $0"));
  return usageView(a.usage);
}

function metaLine(a) {
  const bd = Object.entries(a.study_type_breakdown || {}).map(([k, v]) => `${STUDY_LABELS[k] || k} ${v}`).join(" · ");
  const dbg = a.retrieval_debug || {};
  const tm = dbg.timings || {};
  const tmText = Object.entries(tm).map(([k, v]) => `${k} ${v}s`).join(" · ");
  const nFull = (dbg.full_article_pmids || []).length;
  const read = nFull
    ? `read ${nFull} article${nFull === 1 ? "" : "s"} in full${dbg.context_chunks ? ` · ${dbg.context_chunks} passages` : ""}`
    : (dbg.context_chunks ? `${dbg.context_chunks} passages` : "");
  if (a.off_topic) return el("div", { class: "meta" }, el("span", {}, "no search run"), el("span", {}, `${a.latency_s}s`));
  return el("div", { class: "meta" },
    read ? el("span", {}, read) : null,
    el("span", {}, `${plural(new Set(a.citations.map(c => c.pmid)).size, "article")} cited · ${plural(a.citations.length, "citation")}${bd ? ` (${bd})` : ""}`),
    el("span", {}, a.citation_validity == null ? "no citations" : `citation validity ${Math.round(a.citation_validity * 100)}%`),
    a.claim_support_rate == null ? null : el("span", {
      title: "Share of cited sentences re-checked against their own passage alone and found to carry the same scope",
    }, `claim support ${Math.round(a.claim_support_rate * 100)}% of ${(a.accuracy || {}).claims_checked || 0} checked`),
    a.cached ? el("span", {}, "served from history") : el("span", {}, `${a.latency_s}s`),
    el("span", {}, a.model), el("span", {}, `retrieval: ${a.retrieval_mode}`),
    dbg.answer_prompt_tokens ? el("span", { title: "Input tokens of the answer call (the 100K price tier is avoided)" },
      `answer prompt ${dbg.answer_prompt_tokens_exact ? "" : "≈"}${dbg.answer_prompt_tokens.toLocaleString()} tokens`
      + (dbg.passages_dropped_for_size ? ` (${dbg.passages_dropped_for_size} low-ranked passages left out to stay under the limit)` : "")
      + (dbg.answer_prompt_over_limit ? " ⚠ over the limit" : "")) : null,
    tmText && !a.cached ? el("span", {}, tmText) : null);
}

function notices(a) {
  const notes = [];
  if (a.off_topic) return [];  // the answer already says why; counts and gap notes would be noise
  if (a.insufficient_evidence) notes.push("The corpus does not fully answer this question.");
  if ((a.gaps || []).length) notes.push(`Gaps: ${a.gaps.join(" · ")}`);
  if ((a.conflicts || []).length) notes.push(`Conflicting evidence: ${a.conflicts.join(" · ")}`);
  if ((a.abstract_only_pmids || []).length) notes.push(`Relies on abstract-only articles: ${a.abstract_only_pmids.join(", ")}`);
  if ((a.invalid_citations || []).length) notes.push(`Removed citations not found in the retrieved context: ${a.invalid_citations.join(", ")}`);
  const acc = a.accuracy || {};
  for (const c of acc.flagged_claims || []) {
    const why = c.verdict === "unsupported" ? "not stated in the passage it cites"
      : c.defects.includes("quantity") ? "states a number that is in none of the passages it cites"
        : c.defects.includes("strength") ? "claims more than its study design supports"
          : c.missing_qualifier || "broader than the passage it cites";
    notes.push(`Check this sentence (${why}): ${c.text}`);
  }
  for (const u of acc.ungrounded_scope || []) {
    notes.push(`Scope blanked (${u.fields.join(", ")} not supported by the cited passage): ${u.finding}`);
  }
  for (const g of acc.dropped_gaps || []) notes.push(`Dropped from the gap list (the answer reports on it): ${g}`);
  return notes.map(n => el("div", { class: "notice" }, n));
}

function turnCard(a, i) {
  const box = el("div", { class: "answer" });
  renderAnswer(box, a.answer);
  let summaryBox = null;
  if (a.summary) {
    const sb = el("div", { class: "answer" });
    renderAnswer(sb, a.summary);
    const more = (a.summary_missing_pmids || []);
    const rows = a.evidence_table || [];
    const left = (a.summary_uncovered_rows || []).map(i => rows[i]).filter(Boolean);
    const cov = a.summary_coverage == null ? null
      : `Summary covers ${rows.length - left.length}/${rows.length} findings in the evidence table`;
    summaryBox = el("div", { class: "summary" }, el("h3", {}, "Summary"), sb,
      cov ? el("p", { class: left.length ? "hint warn" : "hint" }, cov) : null,
      left.length ? el("div", { class: "also" }, el("p", { class: "hint" }, "Also reported (not in the summary above):"),
        el("ul", {}, ...left.map(r => el("li", {}, r.finding, " ", el("span", { class: `tag ev-${r.evidence}` },
          r.evidence === "direct" ? "Direct" : "Indirect"), " ", sourceLink(`PMID:${r.pmid}`),
          r.section ? ` §${r.section}` : "")))) : null,
      more.length ? el("p", { class: "hint" }, "Also in the full answer: ",
        ...more.flatMap((p, k) => [k ? ", " : "", sourceLink(`PMID:${p}`)])) : null,
      el("h3", {}, "Full answer (every study)"));
  }
  const sub = [];
  if (a.standalone_question) sub.push(`Searched as: ${a.standalone_question}`);
  if (a.asked_at) sub.push(ago(a.asked_at));
  const actions = el("div", { class: "turn-actions" },
    a.off_topic ? null : el("button", { type: "button", onclick: () => select(i, true) }, "Sources and passages"),
    a.cached ? el("span", { class: "tag saved" }, "Saved answer · no new API cost") : null,
    a.cached ? el("button", { type: "button", title: "Ask again (costs an API call) and start a new conversation",
      onclick: () => ask(a.question, { regenerate: true, fresh: true }) }, "Regenerate") : null);
  return el("article", { class: "card turn", "aria-current": i === selected ? "true" : "false" },
    el("div", { class: "q" }, a.question),
    sub.length ? el("div", { class: "q-meta" }, sub.join(" · ")) : null,
    summaryBox, box, evidenceView(a), metaLine(a), answerUsage(a), ...notices(a), actions);
}

function renderThread() {
  $("thread").replaceChildren(...turns.map(turnCard));
  $("chat-title").textContent = convId ? (turns[0]?.question || "Conversation") : "Ask the corpus";
  $("q").placeholder = convId ? "Ask a follow-up question…" : "e.g. What is the role of TGF-β signaling in cardiac fibrosis and vascular remodeling?";
  $("examples").classList.toggle("hidden", !!convId);
}

function factRows(facts, empty) {
  return facts.length ? facts.map(f => el("tr", {},
    el("td", {}, f.source), el("td", {}, f.rel), el("td", {}, f.target),
    el("td", { class: "dir" }, [DIR[f.direction] || "", f.effect_size, f.p_value ? `p=${f.p_value}` : ""].filter(Boolean).join(" ") || "—"),
    el("td", {}, STUDY_LABELS[f.study_type] || f.study_type || "—"),
    el("td", { class: "key" }, sourceLink(`PMID:${f.pmid}`)),
    el("td", { class: "quote" }, f.evidence ? `“${f.evidence}”` : "—")))
    : [el("tr", {}, el("td", { colspan: "7", class: "empty" }, empty))];
}

function renderDetails(a, n) {
  $("result").classList.remove("hidden");
  $("sources-card").classList.remove("hidden");
  $("detail-title").textContent = n ? `Sources and passages for question ${n}` : "Sources and passages";
  $("sources").replaceChildren(...(a.citations.length ? a.citations.map(c => el("div", { class: "source" },
    el("div", { class: "t" }, c.title || `PMID ${c.pmid}`),
    el("div", { class: "k" }, sourceLink(`PMID:${c.pmid} §${c.section}`), c.year ? ` · ${c.year}` : "",
      el("span", { class: "tag" }, STUDY_LABELS[c.study_type] || c.study_type || "other"),
      c.full_text_available ? null : el("span", { class: "tag abstract" }, "abstract only"))))
    : [el("div", { class: "empty" }, "No citations.")]));
  $("facts").replaceChildren(...factRows(a.graph_facts || [], "No graph facts for this question."));
  const fullSet = new Set((a.retrieval_debug || {}).full_article_pmids || []);
  $("context").replaceChildren(...(a.context || []).map((c, i) => el("tr", {},
    el("td", { class: "num" }, i + 1),
    el("td", { class: "key" }, sourceLink(`PMID:${c.pmid}`), fullSet.has(c.pmid) ? el("span", { class: "tag" }, "full text") : null),
    el("td", {}, c.section_title || c.section), el("td", {}, STUDY_LABELS[c.study_type] || c.study_type),
    el("td", { class: "title" }, c.article_title || ""), el("td", { class: "num" }, c.rerank_score?.toFixed?.(2) ?? "—"))));
}

function select(i, scroll = false) {
  selected = i;
  if (turns[i]) renderDetails(turns[i], turns.length > 1 ? i + 1 : 0);
  document.querySelectorAll(".turn").forEach((n, j) => n.setAttribute("aria-current", j === i ? "true" : "false"));
  if (scroll) $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function setUrl() {
  const u = new URL(location.href);
  if (convId) u.searchParams.set("c", convId); else u.searchParams.delete("c");
  history.replaceState(null, "", u);
}

function filtersFromForm() {
  const filters = {};
  if ($("study").value) filters.study_types = [$("study").value];
  if ($("full-only").checked) filters.full_text_only = true;
  return filters;
}

async function passages(query) {
  const btn = $("passages-btn"), msg = $("ask-msg");
  btn.disabled = true; msg.className = "msg";
  msg.replaceChildren(el("span", { class: "spinner" }), "Searching (no answer generated)…");
  try {
    const r = await api("/api/search", { method: "POST", body: { query, filters: filtersFromForm(), top_k: 15,
      use_graph: $("use-graph").checked, rerank: $("use-rerank").checked } });
    const tm = Object.entries((r.retrieval_debug || {}).timings || {}).map(([k, v]) => `${k} ${v}s`).join(" · ");
    msg.replaceChildren(`${r.chunks.length} passages · retrieval: ${r.mode}${tm ? " · " + tm : ""}`,
      usageView(r.usage) || "");
    $("result").classList.remove("hidden");
    $("sources-card").classList.add("hidden");
    $("detail-title").textContent = `Passages for: ${query}`;
    $("facts").replaceChildren(...factRows(r.graph_facts, "No graph facts."));
    $("context").replaceChildren(...r.chunks.map((c, i) => el("tr", {},
      el("td", { class: "num" }, i + 1), el("td", { class: "key" }, sourceLink(`PMID:${c.pmid}`)),
      el("td", {}, c.section_title || c.section), el("td", {}, STUDY_LABELS[c.study_type] || c.study_type),
      el("td", { class: "title" }, el("strong", {}, c.article_title || ""), c.article_full_text === false ? " (abstract only)" : "",
        el("div", { class: "hint" }, (c.text || "").slice(0, 400) + ((c.text || "").length > 400 ? "…" : ""))),
      el("td", { class: "num" }, c.rerank_score?.toFixed?.(2) ?? "—"))));
    setConn(true);
  } catch (e) { msg.className = "msg err"; msg.textContent = e.message; }
  finally { btn.disabled = false; }
}

async function ask(question, { regenerate = false, fresh = false } = {}) {
  const btn = $("ask-btn"), msg = $("ask-msg");
  btn.disabled = true; msg.className = "msg";
  const followUp = !!convId && !fresh;
  msg.replaceChildren(el("span", { class: "spinner" }),
    followUp ? "Reading the conversation, searching, drafting a cited answer…" : "Searching the graph and corpus, reranking, drafting a cited answer…");
  try {
    const a = await api("/api/ask", { method: "POST", body: {
      question, filters: filtersFromForm(), use_graph: $("use-graph").checked, rerank: $("use-rerank").checked,
      conversation_id: followUp ? convId : null, regenerate } });
    msg.textContent = a.cached ? "This question was answered before with the same corpus and settings, so the saved answer is shown." : "";
    if (!followUp) turns = [];
    convId = a.conversation_id || convId;
    turns.push(a);
    renderThread();
    select(turns.length - 1);
    setUrl();
    $("q").value = "";
    loadHistory();
    setConn(true);
  } catch (e) { msg.className = "msg err"; msg.textContent = e.message; }
  finally { btn.disabled = false; }
}

async function openConversation(id) {
  const msg = $("ask-msg");
  msg.className = "msg"; msg.textContent = "Loading conversation…";
  try {
    const c = await api(`/api/conversations/${encodeURIComponent(id)}`);
    convId = c.id; turns = c.turns;
    renderThread();
    select(turns.length - 1);
    setUrl();
    msg.textContent = "";
    markHistory();
  } catch (e) { msg.className = "msg err"; msg.textContent = e.message; }
}

function newConversation() {
  convId = null; turns = []; selected = -1;
  renderThread(); setUrl(); markHistory();
  $("result").classList.add("hidden");
  $("ask-msg").textContent = "";
  $("q").focus();
}

function markHistory() {
  document.querySelectorAll(".hist-item").forEach(n => n.setAttribute("aria-current", n.dataset.id === convId ? "true" : "false"));
}

async function loadHistory() {
  try {
    const rows = await api("/api/conversations?limit=50");
    $("history-list").replaceChildren(...(rows.length ? rows.map(r => el("div", { class: "hist-item", "data-id": r.id },
      el("button", { type: "button", class: "open", title: r.title, onclick: () => openConversation(r.id) },
        (r.title || "Untitled").length > 70 ? r.title.slice(0, 68) + "…" : r.title,
        el("small", {}, `${r.turns} question${r.turns === 1 ? "" : "s"} · ${ago(r.updated_at)}`)),
      el("button", { type: "button", class: "link", title: "Remove from history", "aria-label": "Remove from history",
        onclick: async () => {
          if (!confirm("Remove this conversation from history? Saved answers are kept.")) return;
          await api(`/api/conversations/${encodeURIComponent(r.id)}`, { method: "DELETE" });
          if (r.id === convId) newConversation();
          loadHistory();
        } }, "×")))
      : [el("div", { class: "empty" }, "No conversations yet.")]));
    markHistory();
  } catch { /* history is optional */ }
}

$("examples").replaceChildren(...EXAMPLES.map(x => el("button", { type: "button", class: "chip", onclick: () => { $("q").value = x; $("q").focus(); } },
  x.length > 60 ? x.slice(0, 58) + "…" : x)));
$("ask-form").addEventListener("submit", (ev) => { ev.preventDefault(); const q = $("q").value.trim(); if (q.length >= 5) ask(q); });
$("passages-btn").addEventListener("click", () => { const q = $("q").value.trim(); if (q.length >= 2) passages(q); });
$("new-chat").addEventListener("click", newConversation);
$("q").addEventListener("keydown", (ev) => { if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) $("ask-form").requestSubmit(); });
api("/api/stats").then(() => setConn(true)).catch(() => setConn(false));
loadHistory();
const startId = new URL(location.href).searchParams.get("c");
if (startId) openConversation(startId); else renderThread();
