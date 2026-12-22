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

function passageId(c) {
  return c.chunk_id || c._id || "";
}

function rerankLabel(dbg) {
  const topK = dbg.rerank_top_k != null ? ` · Top-${dbg.rerank_top_k}` : "";
  if (dbg.rerank_requested === false) return `reranking disabled${topK}`;
  if (dbg.rerank_backend === "llm") return `LLM reranking (${dbg.rerank_model || "configured model"})${topK}`;
  if (dbg.rerank_backend === "none") return `reranking disabled (fused order)${topK}`;
  return `reranking algorithm${topK}`;
}

function rerankScoreView(c, dbg) {
  if (c.rerank_score == null) {
    if (dbg && dbg.rerank_requested === false) return "Reranking off";
    if (c.full_article) return "Not reranked";
    return "Not reranked";
  }
  const source = c.rerank_score_source === "article"
    ? "article score"
    : c.rerank_score_source === "passage"
      ? "passage score"
      : "rerank score";
  return `${c.rerank_score.toFixed(2)} (${source})`;
}

function passageView(text, max = 180) {
  const normalized = String(text || "").replace(/\s+/g, " ").trim();
  if (!normalized) return el("span", { class: "hint" }, "—");
  const preview = normalized.length > max ? `${normalized.slice(0, max).trimEnd()}…` : normalized;
  if (normalized === preview) return el("span", { class: "passage-preview" }, normalized);
  return el("details", { class: "passage-preview" },
    el("summary", {}, preview),
    el("div", { class: "passage-full" }, normalized));
}

function renderGraphFactDetails(facts, selectedName, question) {
  const box = $("facts");
  if (!box) return;
  box.replaceChildren();
  if (!selectedName) {
    box.append(el("p", { class: "graph-fact-prompt" }, "Select a node to view its relations and evidence."));
    return;
  }

  const related = facts.filter(f => String(f.source || "").trim() === selectedName
    || String(f.target || "").trim() === selectedName);
  const heading = el("div", { class: "graph-fact-heading" },
    el("div", {}, el("span", { class: "mindmap-kicker" }, "SELECTED ENTITY"),
      el("h3", {}, selectedName),
      el("p", { class: "hint" }, `${related.length} relation${related.length === 1 ? "" : "s"} · ${question || "current question"}`)),
    el("button", { type: "button", class: "link", onclick: () => renderMindMap(facts, question) }, "Clear selection"));
  box.append(heading);

  if (!related.length) {
    box.append(el("p", { class: "hint" }, "No relations found for this entity."));
    return;
  }

  const cards = related.map(f => {
    const effect = [DIR[f.direction] || "", f.effect_size, f.p_value ? `p=${f.p_value}` : ""]
      .filter(Boolean).join(" ") || "Effect not recorded";
    const details = [
      el("span", { class: "tag" }, `Effect: ${effect}`),
      el("span", { class: "tag" }, `Study: ${STUDY_LABELS[f.study_type] || f.study_type || "other"}`),
      el("span", { class: "tag" }, "From ", sourceLink(`PMID:${f.pmid}`)),
      f.chunk_id ? el("span", { class: "tag key" }, `Chunk ID: ${f.chunk_id}`) : null,
    ].filter(Boolean);
    return el("article", { class: "graph-fact-card" },
      el("div", { class: "graph-fact-flow" },
        el("strong", {}, f.source || "—"),
        el("span", { class: "graph-relation" }, String(f.rel || "RELATED_TO").replace(/_/g, " ")),
        el("strong", {}, f.target || "—")),
      el("div", { class: "graph-fact-meta" }, ...details),
      f.passage_text || f.evidence ? el("details", { class: "graph-fact-evidence" },
        el("summary", {}, "Show source passage and quote"),
        f.passage_text ? el("div", {}, passageView(f.passage_text, 220)) : null,
        f.evidence ? el("blockquote", {}, `“${f.evidence}”`) : null) : null);
  });
  box.append(...cards);
}

function renderMindMap(facts, question, selectedName = null) {
  const box = $("mindmap");
  if (!box) return;
  box.replaceChildren();
  if (!facts || !facts.length) {
    box.append(el("div", { class: "empty" }, "No graph relations for this question."));
    renderGraphFactDetails([], null, question);
    return;
  }

  const ns = "http://www.w3.org/2000/svg";
  const width = 1000;
  const nodeWidth = 220;
  const nodeHeight = 58;
  const rowGap = 92;
  const top = 190;
  const columns = { source: 155, both: 500, target: 845 };
  const svg = document.createElementNS(ns, "svg");
  const nodeMap = new Map();
  const edges = new Map();
  facts.forEach(f => {
    const source = String(f.source || "").trim();
    const target = String(f.target || "").trim();
    const relation = String(f.rel || "RELATED_TO").trim();
    if (!source || !target) return;
    for (const [name, side, type] of [[source, "source", f.source_label], [target, "target", f.target_label]]) {
      const node = nodeMap.get(name) || { name, source: false, target: false, degree: 0, type: "" };
      node[side] = true;
      node.degree++;
      if (type && !node.type) node.type = String(type);
      nodeMap.set(name, node);
    }
    const key = [source, relation, target].join("\u001f");
    const edge = edges.get(key) || { source, relation, target, pmids: new Set(), count: 0 };
    edge.count++;
    if (f.pmid) edge.pmids.add(String(f.pmid));
    edges.set(key, edge);
  });

  const nodes = [...nodeMap.values()];
  if (!nodes.length) {
    box.append(el("div", { class: "empty" }, "No graph relations for this question."));
    renderGraphFactDetails([], null, question);
    return;
  }
  nodes.forEach(node => {
    node.column = node.source && node.target ? "both" : node.source ? "source" : "target";
  });
  const groups = Object.fromEntries(Object.keys(columns).map(side => [
    side,
    nodes.filter(node => node.column === side)
      .sort((a, b) => (b.degree - a.degree) || a.name.localeCompare(b.name)),
  ]));
  const maxRows = Math.max(...Object.values(groups).map(group => group.length));
  const height = Math.max(520, top + maxRows * rowGap + 40);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "group");
  svg.setAttribute("aria-label", "Mind map of graph relations");

  const defs = document.createElementNS(ns, "defs");
  const marker = document.createElementNS(ns, "marker");
  marker.setAttribute("id", "mindmap-arrow");
  marker.setAttribute("markerWidth", "8");
  marker.setAttribute("markerHeight", "8");
  marker.setAttribute("refX", "7");
  marker.setAttribute("refY", "3");
  marker.setAttribute("orient", "auto");
  marker.setAttribute("markerUnits", "strokeWidth");
  const arrow = document.createElementNS(ns, "path");
  arrow.setAttribute("d", "M0,0 L0,6 L8,3 z");
  arrow.setAttribute("class", "mindmap-arrow");
  marker.append(arrow);
  defs.append(marker);
  svg.append(defs);

  const positions = new Map();
  Object.entries(groups).forEach(([side, group]) => {
    group.forEach((node, index) => {
      positions.set(node.name, { x: columns[side], y: top + index * rowGap, node });
    });
  });

  const addText = (parent, text, x, y, attrs = {}) => {
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", x);
    t.setAttribute("y", y);
    Object.entries(attrs).forEach(([k, v]) => t.setAttribute(k, v));
    t.textContent = text;
    parent.append(t);
    return t;
  };

  const questionGroup = document.createElementNS(ns, "g");
  const questionBox = document.createElementNS(ns, "rect");
  questionBox.setAttribute("x", "32");
  questionBox.setAttribute("y", "18");
  questionBox.setAttribute("width", String(width - 64));
  questionBox.setAttribute("height", "76");
  questionBox.setAttribute("rx", "16");
  questionBox.setAttribute("class", "mindmap-question");
  questionGroup.append(questionBox);
  addText(questionGroup, "QUESTION", 54, 44, { "class": "mindmap-kicker" });
  const questionLabel = String(question || "Graph relations").replace(/\s+/g, " ").trim();
  addText(questionGroup, questionLabel.length > 112 ? `${questionLabel.slice(0, 109)}…` : questionLabel,
    54, 70, { "class": "mindmap-question-text" });
  svg.append(questionGroup);

  const headers = [
    ["source", "SOURCE"],
    ["both", "CONNECTED"],
    ["target", "TARGET"],
  ];
  headers.forEach(([side, label]) => {
    if (!groups[side].length) return;
    addText(svg, label, columns[side], 132, { "text-anchor": "middle", "class": "mindmap-column-label" });
  });

  const relatedNodes = new Set();
  if (selectedName) {
    facts.forEach(f => {
      const source = String(f.source || "").trim();
      const target = String(f.target || "").trim();
      if (source === selectedName && target) relatedNodes.add(target);
      if (target === selectedName && source) relatedNodes.add(source);
    });
  }
  const edgeGroup = document.createElementNS(ns, "g");
  const pairTotals = new Map();
  for (const edge of edges.values()) {
    const pair = [edge.source, edge.target].join("\u001f");
    pairTotals.set(pair, (pairTotals.get(pair) || 0) + 1);
  }
  const pairSeen = new Map();
  for (const edge of edges.values()) {
    if (!positions.has(edge.source) || !positions.has(edge.target)) continue;
    if (!selectedName || (edge.source !== selectedName && edge.target !== selectedName)) continue;
    const from = positions.get(edge.source);
    const to = positions.get(edge.target);
    const direction = Math.sign(to.x - from.x) || 1;
    const startX = from.x + direction * (nodeWidth / 2);
    const endX = to.x - direction * (nodeWidth / 2 + 8);
    const bend = Math.max(44, Math.abs(endX - startX) * 0.28);
    const pair = [edge.source, edge.target].join("\u001f");
    const pairIndex = pairSeen.get(pair) || 0;
    pairSeen.set(pair, pairIndex + 1);
    const parallelOffset = (pairIndex - (pairTotals.get(pair) - 1) / 2) * 18;
    const lane = (from.y === to.y ? 0 : Math.sign(to.y - from.y) * Math.min(48, Math.abs(to.y - from.y) * 0.2))
      + parallelOffset;
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", `M ${startX} ${from.y} C ${startX + direction * bend} ${from.y + lane}, `
      + `${endX - direction * bend} ${to.y - lane}, ${endX} ${to.y}`);
    path.setAttribute("class", "mindmap-edge is-active");
    path.setAttribute("marker-end", "url(#mindmap-arrow)");
    const edgeTitle = document.createElementNS(ns, "title");
    edgeTitle.textContent = `${edge.source} ${edge.relation} ${edge.target}`
      + (edge.pmids.size ? ` — PMID ${[...edge.pmids].join(", ")}` : "")
      + (edge.count > 1 ? ` — ${edge.count} facts` : "");
    path.append(edgeTitle);
    edgeGroup.append(path);
  }
  svg.append(edgeGroup);

  nodes.forEach(node => {
    const pos = positions.get(node.name);
    const g = document.createElementNS(ns, "g");
    const isSelected = selectedName === node.name;
    const isRelated = relatedNodes.has(node.name);
    g.setAttribute("class", `mindmap-node mindmap-entity${isSelected ? " is-selected" : ""}${isRelated ? " is-related" : ""}`);
    g.setAttribute("role", "button");
    g.setAttribute("tabindex", "0");
    g.setAttribute("aria-label", `${node.name}, ${node.degree} relations`);
    g.setAttribute("aria-pressed", String(isSelected));
    g.setAttribute("data-node-name", node.name);
    const activate = () => {
      const next = isSelected ? null : node.name;
      renderMindMap(facts, question, next);
      const focusTarget = [...box.querySelectorAll(".mindmap-entity")]
        .find(item => item.dataset.nodeName === node.name);
      focusTarget?.focus();
    };
    g.addEventListener("click", activate);
    g.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        activate();
      }
    });
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", pos.x - nodeWidth / 2);
    rect.setAttribute("y", pos.y - nodeHeight / 2);
    rect.setAttribute("width", String(nodeWidth));
    rect.setAttribute("height", String(nodeHeight));
    rect.setAttribute("rx", "14");
    rect.setAttribute("class", `mindmap-node-card mindmap-${node.column}`);
    g.append(rect);
    const label = node.name.length > 48 ? `${node.name.slice(0, 46)}…` : node.name;
    const lines = [];
    for (const word of label.split(/\s+/)) {
      const last = lines.length - 1;
      if (last < 0 || `${lines[last]} ${word}`.trim().length > 27) lines.push(word);
      else lines[last] += ` ${word}`;
    }
    if (lines.length > 2) {
      lines.length = 2;
      lines[1] = `${lines[1].slice(0, 24).trimEnd()}…`;
    }
    const text = document.createElementNS(ns, "text");
    text.setAttribute("x", pos.x);
    text.setAttribute("y", pos.y - (lines.length > 1 ? 3 : -4));
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("class", "mindmap-node-label");
    lines.forEach((line, index) => {
      const tspan = document.createElementNS(ns, "tspan");
      tspan.setAttribute("x", pos.x);
      tspan.setAttribute("dy", index ? "16" : "0");
      tspan.textContent = line;
      text.append(tspan);
    });
    g.append(text);
    if (node.type) addText(g, node.type, pos.x, pos.y + 24, { "text-anchor": "middle", "class": "mindmap-node-type" });
    const titleNode = document.createElementNS(ns, "title");
    titleNode.textContent = `${node.name}${node.type ? ` (${node.type})` : ""} — ${node.degree} relation${node.degree === 1 ? "" : "s"}`;
    g.append(titleNode);
    svg.append(g);
  });

  const legend = el("div", { class: "mindmap-legend" },
    el("span", {}, el("i", { class: "mindmap-dot source" }), "Source"),
    el("span", {}, el("i", { class: "mindmap-dot connected" }), "Source and target"),
    el("span", {}, el("i", { class: "mindmap-dot target" }), "Target"),
    el("span", { class: "hint" }, "Click a node to reveal its relations"),
    el("span", { class: "hint" }, `${nodes.length} entities · ${edges.size} unique relations`));
  box.append(legend);
  box.append(svg);
  renderGraphFactDetails(facts, selectedName, question);
}

function dedupePassages(chunks) {
  const out = [];
  const seen = new Set();
  for (const c of chunks || []) {
    const id = passageId(c);
    const key = id ? `id:${id}` : `text:${[c.pmid || "", c.section || "", c.section_title || "", c.text || ""].join("\n")}`;
    if (!seen.has(key)) {
      seen.add(key);
      out.push(c);
    }
  }
  return out;
}

// Inline markdown subset (headings, bullets, paragraphs) rendered with DOM nodes only; citations become links.
function inline(parent, text, citationNumbers = new Map()) {
  const re = /\[(PMID:[^\]]+)\]/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    parent.append(text.slice(last, m.index).replace(/\*\*/g, ""));
    m[1].split(/\s*;\s*/).forEach((k, i) => {
      if (i) parent.append(" ");
      const pmid = /^PMID:\s*(\d+)/.exec(k);
      const section = /§\s*(.+)$/.exec(k);
      if (pmid) {
        const number = citationNumbers.get(pmid[1]) || pmid[1];
        const sup = el("sup", { class: "cite" }, String(number));
        sup.append(section ? ` (${section[1].trim()})` : "");
        sup.onclick = () => window.open(`https://pubmed.ncbi.nlm.nih.gov/${pmid[1]}/`, "_blank", "noopener,noreferrer");
        parent.append(sup);
      } else {
        parent.append(sourceLink(k, "cite"));
      }
    });
    last = m.index + m[0].length;
  }
  parent.append(text.slice(last).replace(/\*\*/g, ""));
}

// One article, one number. Citation objects are keyed by (pmid, section) server-side, so a paper cited in two
// sections arrives twice; numbering the raw list makes the body's numbers run ahead of the reference list.
// renderAnswer and referenceView MUST number the same deduplicated list.
function uniqueCitations(citations = []) {
  const seen = new Set();
  return citations.filter(c => (seen.has(String(c.pmid)) ? false : seen.add(String(c.pmid))));
}

// Every article the turn's text cites, numbered once. Starts from a.citations (which carries the metadata), then
// appends a stub for any PMID that appears in the answer or summary but not in that list, so the reference list
// is never missing an entry the body points at.
function citationsForTurn(a) {
  const cites = uniqueCitations(a.citations || []);
  const known = new Set(cites.map(c => String(c.pmid)));
  const text = `${a.answer || ""}\n${a.summary || ""}`;
  for (const m of text.matchAll(/\[(PMID:[^\]]+)\]/g)) {
    for (const part of m[1].split(/\s*;\s*/)) {
      const pm = /^PMID:\s*(\d+)/.exec(part.trim());
      if (pm && !known.has(pm[1])) {
        known.add(pm[1]);
        cites.push({ pmid: pm[1], section: "", title: null, year: null, authors: null, journal: null, unresolved: true });
      }
    }
  }
  return cites;
}

function renderAnswer(box, md, citations = []) {
  box.replaceChildren();
  let list = null;
  const citationNumbers = new Map();
  uniqueCitations(citations).forEach((c, i) => citationNumbers.set(String(c.pmid), i + 1));
  for (const raw of (md || "").split("\n")) {
    const line = raw.trim();
    if (!line) { list = null; continue; }
    const h = /^#{1,4}\s+(.*)$/.exec(line);
    if (h) { list = null; box.append(el("h3", {}, h[1].replace(/\*\*/g, ""))); continue; }
    const b = /^[-*•]\s+(.*)$/.exec(line);
    if (b) { if (!list) { list = el("ul"); box.append(list); } const li = el("li"); inline(li, b[1], citationNumbers); list.append(li); continue; }
    list = null;
    const p = el("p"); inline(p, line, citationNumbers); box.append(p);
  }
}

// ---------- tokens and cost per question ----------
const STEP_LABELS = { question_scope: "Off-topic check", question_entities: "Graph lookup (entities)",
  rewrite_followup: "Follow-up rewrite", embed_query: "Question embedding", embed_document: "Embedding",
  rerank_scores: "Rerank", rerank_cache: "Rerank (decision cache)",
  rerank_disabled: "Rerank (disabled)", rerank_failed: "Rerank (fallback)",
  rerank: "Rerank", answer: "Answer", verify_claims: "Verify claims" };
const usd = (v) => (v == null ? "—" : v === 0 ? "$0" : v < 0.01 ? `$${v.toFixed(5)}` : `$${v.toFixed(4)}`);
const num = (n) => (n ?? 0).toLocaleString();

function usageView(u, note, rerankStatus) {
  if (!u) return null;
  const steps = Object.entries(u.steps || {});
  const rs = rerankStatus || {};
  if (rs.backend || rs.api_calls != null) {
    const step = rs.cache_only ? "rerank_cache"
      : rs.api_calls > 0 ? "rerank_scores"
      : rs.failed ? "rerank_failed"
      : rs.backend === "none" || rs.backend === "disabled" ? "rerank_disabled"
      : "rerank";
    steps.push([step, {
      model: rs.model || "none",
      calls: rs.api_calls || 0,
      input_tokens: 0,
      output_tokens: 0,
      cost_usd: 0,
    }]);
  }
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

function referenceView(a, citations = null) {
  const list = citations || citationsForTurn(a);
  if (!list.length) return null;
  return el("div", { class: "references" },
    el("h3", {}, "References"),
    el("ol", {}, ...list.map((c, i) => el("li", {},
      c.authors ? `${c.authors}. ` : "",
      c.title ? `${c.title}. ` : "",
      c.journal ? el("em", {}, c.journal) : null,
      c.year ? ` (${c.year}). ` : c.unresolved ? "" : ". ",
      sourceLink(`PMID:${c.pmid}`),
      c.unresolved ? el("span", { class: "hint" }, " — citation metadata not resolved") : null))));
}

function answerUsage(a) {
  const rs = (a.retrieval_debug || {}).rerank_status;
  if (a.cached) return a.original_usage ? usageView(a.original_usage, "(original answer; this view cost $0)", rs)
    : el("div", { class: "meta usage" }, el("span", {}, "Served from history · $0"));
  return usageView(a.usage, null, rs);
}

function metaLine(a) {
  const bd = Object.entries(a.study_type_breakdown || {}).map(([k, v]) => `${STUDY_LABELS[k] || k} ${v}`).join(" · ");
  const dbg = a.retrieval_debug || {};
  const nFull = (dbg.full_article_pmids || []).length;
  const read = nFull
    ? `read ${nFull} article${nFull === 1 ? "" : "s"} in full${dbg.context_chunks ? ` · ${dbg.context_chunks} passages` : ""}`
    : (dbg.context_chunks ? `${dbg.context_chunks} passages` : "");
  if (a.off_topic) return el("div", { class: "meta" }, el("span", {}, "no search run"));
  return el("div", { class: "meta" },
    read ? el("span", {}, read) : null,
    el("span", {}, `${plural(new Set(a.citations.map(c => c.pmid)).size, "article")} cited · ${plural(a.citations.length, "citation")}${bd ? ` (${bd})` : ""}`),
    el("span", {}, a.citation_validity == null ? "no citations" : `citation validity ${Math.round(a.citation_validity * 100)}%`),
    a.claim_support_rate == null ? null : el("span", {
      title: "Share of cited sentences re-checked against their own passage alone and found to carry the same scope",
    }, `claim support ${Math.round(a.claim_support_rate * 100)}% of ${(a.accuracy || {}).claims_checked || 0} checked`));
}

function developerDetails(a) {
  const dbg = a.retrieval_debug || {};
  const tm = dbg.timings || {};
  const tmText = Object.entries(tm).map(([k, v]) => `${k} ${v}s`).join(" · ");
  const rs = dbg.rerank_status;
  const reranker = dbg.rerank_requested === false ? "reranking: disabled"
    : dbg.rerank_backend === "llm" ? `reranking: LLM (${dbg.rerank_model || "configured model"})`
    : "reranking: fused order";
  const usage = a.cached && a.original_usage ? usageView(a.original_usage, "(original answer; this view cost $0)", rs)
    : answerUsage(a);
  return el("details", { class: "usage developer-details" },
    el("summary", { class: "meta" }, el("span", {}, "Developer details")),
    el("div", { class: "meta" },
      el("span", {}, `model: ${a.model || "unknown"}`),
      el("span", {}, `latency: ${a.latency_s ?? "—"}s`),
      el("span", {}, `retrieval: ${a.retrieval_mode || "unknown"}`),
      el("span", {}, reranker),
      dbg.extra_coverage ? el("span", {}, "extra coverage: selected full articles") : null,
      tmText ? el("span", {}, tmText) : null,
      dbg.answer_prompt_tokens ? el("span", { title: "Input tokens of the answer call" },
        `answer prompt ${dbg.answer_prompt_tokens_exact ? "" : "≈"}${dbg.answer_prompt_tokens.toLocaleString()} tokens`
        + (dbg.passages_dropped_for_size ? ` (${dbg.passages_dropped_for_size} low-ranked passages left out)` : "")
        + (dbg.answer_prompt_over_limit ? " ⚠ over the limit" : "")) : null),
    usage);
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
  // Number every article once, from a single list shared by the body, the summary and the reference list.
  // Any PMID cited in the text but absent from a.citations is appended as a stub, so a citation never renders
  // as a bare accession number that looks like a reference number.
  const cites = citationsForTurn(a);
  const box = el("div", { class: "answer" });
  renderAnswer(box, a.answer, cites);
  let summaryBox = null;
  const answerFirst = a.answer_first
    ? el("div", { class: "answer-first" }, el("h3", {}, "Answer"), el("p", {}, a.answer_first))
    : null;
  if (a.summary) {
    const sb = el("div", { class: "answer" });
    renderAnswer(sb, a.summary, cites);
    const more = (a.summary_missing_pmids || []);
    summaryBox = el("div", { class: "summary" }, el("h3", {}, "Summary"), sb,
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
    answerFirst, summaryBox, box, evidenceView(a), referenceView(a, cites), metaLine(a),
    ...notices(a), developerDetails(a), actions);
}

function renderThread() {
  $("thread").replaceChildren(...turns.map(turnCard));
  $("chat-title").textContent = convId ? (turns[0]?.question || "Conversation") : "Ask the corpus";
  $("q").placeholder = convId ? "Ask a follow-up question…" : "e.g. What is the role of TGF-β signaling in cardiac fibrosis and vascular remodeling?";
  $("examples").classList.toggle("hidden", !!convId);
}

function renderDetails(a, n) {
  $("result").classList.remove("hidden");
  $("sources-card").classList.remove("hidden");
  const dbg = a.retrieval_debug || {};
  $("detail-title").textContent = n ? `Sources and passages for question ${n}` : "Sources and passages";
  $("sources").replaceChildren(...(a.citations.length ? a.citations.map(c => el("div", { class: "source" },
    el("div", { class: "t" }, c.title || `PMID ${c.pmid}`),
    el("div", { class: "k" }, sourceLink(`PMID:${c.pmid} §${c.section}`), c.year ? ` · ${c.year}` : "",
      el("span", { class: "tag" }, STUDY_LABELS[c.study_type] || c.study_type || "other"),
      c.full_text_available ? null : el("span", { class: "tag abstract" }, "abstract only"))))
    : [el("div", { class: "empty" }, "No citations.")]));
  $("rerank-header").textContent = `Rerank score · ${rerankLabel(dbg)}`;
  const fullSet = new Set((a.retrieval_debug || {}).full_article_pmids || []);
  $("context").replaceChildren(...dedupePassages(a.context || []).map((c, i) => el("tr", {},
    el("td", { class: "num" }, i + 1),
    el("td", { class: "key" }, sourceLink(`PMID:${c.pmid}`), fullSet.has(c.pmid) ? el("span", { class: "tag" }, "full text") : null),
    el("td", { class: "key" }, passageId(c) || "—"),
    el("td", {}, c.section_title || c.section), el("td", {}, STUDY_LABELS[c.study_type] || c.study_type),
    el("td", { class: "title" }, passageView(c.text || "")),
    el("td", { class: "num" }, rerankScoreView(c, dbg)))));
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
    const searchDbg = r.retrieval_debug || {};
    const rerank = rerankLabel(searchDbg);
    msg.replaceChildren(`${r.chunks.length} passages · retrieval: ${r.mode} · ${rerank}${tm ? " · " + tm : ""}`,
      usageView(r.usage, null, r.retrieval_debug.rerank_status) || "");
    $("result").classList.remove("hidden");
    $("sources-card").classList.add("hidden");
    $("detail-title").textContent = `Passages for: ${query}`;
    $("rerank-header").textContent = `Rerank score · ${rerank}`;
    $("context").replaceChildren(...dedupePassages(r.chunks).map((c, i) => el("tr", {},
      el("td", { class: "num" }, i + 1), el("td", { class: "key" }, sourceLink(`PMID:${c.pmid}`)),
      el("td", { class: "key" }, passageId(c) || "—"),
      el("td", {}, c.section_title || c.section), el("td", {}, STUDY_LABELS[c.study_type] || c.study_type),
      el("td", { class: "title" },
        el("strong", {}, c.article_title || ""), c.article_full_text === false ? " (abstract only)" : "",
        passageView(c.text || "")),
      el("td", { class: "num" }, rerankScoreView(c, searchDbg)))));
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
      extra_coverage: $("extra-coverage").checked,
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
