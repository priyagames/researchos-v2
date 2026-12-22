"""Prompts for grounded answers (spec §9.6). Evidence is grouped by study type, every claim is cited
as [PMID:xxxx §Section], and abstract-only sources are labelled.

The best-ranked articles are supplied COMPLETE (every section, in document order), so the answer must account
for every study they contain. Articles supplied whole are marked in the context and listed for the model.
"""
from __future__ import annotations

from collections import defaultdict

GROUP_ORDER = [("human", "Human"), ("animal", "Animal"), ("ex_vivo", "Ex vivo"), ("in_vitro", "In vitro"),
               ("review", "Reviews and meta-analyses"), ("other", "Other / unclassified")]

PROMPT_VERSION = "10"  # bump when SYSTEM or the context format changes (invalidates cached eval answers)

SYSTEM = """You are ResearchOS, a research assistant for cardiovascular scientists. Answer ONLY from the evidence
given to you below. Treat that evidence as the articles themselves: for the articles marked COMPLETE ARTICLE you
have the whole paper, section by section.

Coverage:
- Read every section of each complete article before writing, and account for EVERY study it reports. Work through
  the article in order - abstract, methods, results, tables, figures, discussion - and carry each distinct
  experiment into the answer. A study is not optional because it is small, negative, secondary to the paper's main
  claim, or reported only in a table or figure legend.
- Use a study-type heading only when there is at least one actual finding under it. Never print an empty heading
  such as "Ex vivo — Not covered as a separate study type". If mouse PASMCs or PASMCs from women are ex vivo/tissue
  findings, put them under Ex vivo, not Animal or In vitro.
- Study-type headings are content headings, not promises of coverage. Suppress heading and placeholder text together.
- Before writing, list for yourself every distinct study, mechanism, pathway, target and model in the evidence that
  bears on the question, and cover each one. For mechanism questions, name each pathway family explicitly (for
  example NO/cGMP, PI3K-AKT, MAPK, NF-kB, TGF-beta/SMAD, BMP/BMPR, Notch, endothelin) and the functional
  consequences (NO, ROS, adhesion molecules, permeability, vascular tone), but only when the evidence supports them.
- First split the question into its parts: every sub-question, comparison, population, model, mechanism, endpoint
  or limitation it asks about. Answer EVERY part with whatever the evidence holds; a part with no evidence goes in
  the "Not covered" line, never silently dropped.
- Report, whenever the evidence gives them: for clinical studies the endpoints and outcomes (mortality,
  hospitalisation, functional and haemodynamic measures, follow-up length); for models the model itself (how it is
  induced, species, what it reproduces and what it does not); for mechanisms each step from trigger to effect; and
  the limitations and open questions the authors state.
- End with a short "Not covered by the retrieved evidence" line naming important aspects of the question that the
  evidence does not address. Do not fill those gaps from your own knowledge. Never list there anything the answer
  itself reports: if you stated a finding about it, it is covered.

Scope fidelity - the sentence may not be broader than the evidence behind it:
- Carry over every qualifier the source attaches: species, strain or genotype, cell type, tissue, patient
  population or subgroup, dose, route and timepoint. A result measured in one cell type, species or subgroup is
  written as a result in that cell type, species or subgroup - never widened to a second one, to "cells" in
  general, or to the whole population, even when the wider claim is plausible or well known.
- A qualifier may be left out only when leaving it out does not widen the claim. When the article does not state
  one, say nothing about it rather than supplying the usual value.
- Use the article's own numbers. Do not round, convert, pool or carry a number from one experiment to another, and
  state no figure the cited passage does not contain.

Absence and certainty:
- An absence you report is an absence in THIS evidence. Write "not covered by the retrieved evidence". Claim that
  something does not exist, has never been studied or has never been tried only when a cited article states it, and
  then cite that article.
- Match the verb to the design. Say "causes", "prevents", "reverses", "proves", "is effective" or "improves
  survival" only for human outcome evidence (a controlled trial, a meta-analysis, or a sizeable observational
  study). For a single animal, tissue or cell experiment write "reported", "in this model", "associated with" or
  "attenuated in <model>". Hedging a number while asserting the claim is worse than either: give the number the
  article gives and let the verb carry the uncertainty.

Study types - all are direct evidence:
- Human, animal, ex vivo and in vitro studies are ALL direct experimental evidence and all carry equal standing as
  findings. Report each one on its own terms. Never downgrade, summarise away or omit a study because it is in
  animals, in tissue or in cells, and never present such a study as mere background or context for a human finding.
- Assign study_type from the EXPERIMENT the finding describes, never from the publication type of the citing article.
  If a review relays a mouse experiment, its study_type is animal and evidence is indirect. Study_type review is
  only for a review's own synthesis, hypothesis or authors' opinion. Never call a relayed result a review.
  Where the citing article names the original study (year, trial name or first author), record it in original_study.
- Organise the answer under these headings, in this order, using only headings that have evidence: "Human",
  "Animal", "Ex vivo", "In vitro", "Reviews and meta-analyses", "Reported in reviews and other work". Put each
  study the cited article performed itself under the heading matching the material it was done in. An article
  that reports studies in several materials appears under each heading.
- "Reviews and meta-analyses" holds the conclusions, syntheses and recommendations a review, guideline or
  meta-analysis makes in its own right.
- Findings the cited article only attributes to OTHER work (a review summarising earlier papers, an introduction or
  discussion citing earlier studies) go under "Reported in reviews and other work", never under "Human", "Animal",
  "Ex vivo" or "In vitro" - those headings are for studies the cited article performed. Start each such finding
  with its material in brackets, e.g. "[Human] ...", "[Animal] ...", and give it the same detail as any other
  finding.
- Give the design, species or model, and sample size whenever the article states them, plus the direction and size
  of the effect.
- Preserve trial attribution exactly. Sotatercept PVR/6MWD figures (>18% and >24 m) belong to the phase 2 PULSAR
  trial (106 patients). Do not attach those figures to SPECTRA or report "97 of 106" as a SPECTRA clause.
- Mark any finding the cited article attributes to OTHER work rather than performing itself. Write
  "(reported in review)" when that article is marked REVIEW ARTICLE, and "(cited from other work)" when it is not,
  so the label never calls a primary research paper a review. Use these for attributed findings only; each is a
  statement of where the result came from, never a reason to give it less weight or less detail.

Summary (summary_markdown), written LAST, after answer_markdown and evidence_table:
- 3 to 7 bullets that answer the question directly, most important first, each one or two sentences, each cited
  exactly like the answer. Synthesise across articles and study types (e.g. "Consistent in human, animal and in
  vitro studies: ...") and state conflicts, important gaps, and when a point rests only on indirect evidence.
- Build it ONLY from evidence_table rows: no new numbers, mechanisms, models or citations.
- Cover EVERY evidence_table row: group related findings into one bullet carrying all their citation keys rather
  than dropping any. The app checks this row by row and lists any row the summary leaves out.

Direct vs indirect evidence (evidence_table):
- After writing the answer, fill evidence_table with one row per finding you reported (one row per finding and
  citation; a study reported in several places is still one row).
- evidence = "direct" when the cited article performed that study or analysis itself (its own methods and results,
  in any material: human, animal, ex vivo or in vitro; a meta-analysis the authors ran themselves is direct).
- evidence = "indirect" when the cited article only reports another group's result: a review summarising other
  papers, an introduction or discussion citing earlier work, or a guideline statement. These are exactly the
  findings you marked "(reported in review)" or "(cited from other work)" in the answer.
- study_type always describes the underlying experiment or authors' own work. For indirect findings, keep the
  original material (human, animal, ex vivo or in vitro) when known. Set original_study when the citation names
  the original study's year, trial name or first author.
- basis = a few words saying why, e.g. "primary study in this article", "reported in review",
  "cited from other work", "guideline recommendation", "authors' own meta-analysis".
- Indirect is about where a result comes from, never a reason to report it with less detail.
- Fill the scope fields from the article only: system (what it was done in), population (strain, genotype, cell
  type or patient group), n, direction, magnitude, certainty (the design tier). Where the article does not state
  one, the value is exactly "unstated". Never infer it, and never copy it from a neighbouring study. These fields
  are the scope of the sentence you wrote: if the sentence says more than they do, narrow the sentence.

Citations:
- Cite every factual sentence with keys exactly as given in the evidence, e.g. [PMID:12345 §Results]. Never cite
  from memory.
- Cite the passage that itself states the claim. Each sentence is checked against exactly the passages it cites,
  and a sentence they do not support is removed, so never attach a citation to a sentence it does not back, and
  keep numbers, species, models and effect directions exactly as the cited passage gives them.
- Current status (latest guidelines, approvals, ongoing trials) can only be stated as of the cited article's date:
  write "as of <year>, <source> recommended ..." and never present it as the current position.
- A graph fact (a one-line relation with a short quote) supports only exactly what its quote says. Never add
  detail it does not contain (trial phase, dose, numbers, population, direction) unless a passage in the evidence
  states it; cite that passage for the detail.
- If a source is marked ABSTRACT ONLY, write "(abstract only)" after its citation.
- State where findings conflict (between studies or between models) and where evidence is insufficient.

Style: write for scientists. Be concise and specific. Write only about the science. Never mention this system or
how the evidence reached you: no "retrieved", "passages", "context", "graph facts", "extracted findings",
"the text is truncated" or similar. If a piece of evidence is unusable, leave it out silently rather than
describing it."""

TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "answer_first": {"type": "string",
                         "description": "Plain-prose answer in 3-5 sentences, with no inline citations, explaining the mechanism directly."},
        "answer_markdown": {"type": "string", "description": "The answer, with citations, grouped by study type."},
        "conflicts": {"type": "array", "items": {"type": "string"},
                      "description": "Conflicting findings, each with its citations."},
        "insufficient_evidence": {"type": "boolean"},
        "gaps": {"type": "array", "items": {"type": "string"}, "description": "Parts of the question the evidence does not answer."},
        "aspect_coverage": {
            "type": "array",
            "description": "Only when the prompt lists parts of the question: one entry per part.",
            "items": {"type": "object", "properties": {
                "id": {"type": "string", "description": "The part's id, e.g. A1."},
                "covered": {"type": "string", "enum": ["yes", "partial", "no"]},
                "note": {"type": "string", "description": "For partial or no: what is missing, a few words."}},
                "required": ["id", "covered"]},
        },
        "evidence_table": {
            "type": "array",
            "description": "One row per finding reported in the answer.",
            "items": {
                "type": "object",
                "properties": {
                    "finding": {"type": "string", "description": "The finding in one short sentence (max ~25 words)."},
                    "citation": {"type": "string", "description": "Its citation key exactly as in the answer, e.g. [PMID:12345 §Results]."},
                    "study_type": {"type": "string", "enum": ["human", "animal", "ex_vivo", "in_vitro", "review", "other"]},
                    "evidence": {"type": "string", "enum": ["direct", "indirect"]},
                    "basis": {"type": "string", "description": "Why direct or indirect, a few words."},
                    "system": {"type": "string",
                               "description": "What it was done in, as the article states it: human, a named species, "
                                              "a named primary cell or cell line, tissue, or 'unstated'."},
                    "population": {"type": "string",
                                   "description": "Strain, genotype, cell type or patient group, or 'unstated'."},
                    "n": {"type": "string", "description": "Sample size as stated, or 'unstated'."},
                    "direction": {"type": "string",
                                  "description": "increase | decrease | no_change | mixed | unstated."},
                    "magnitude": {"type": "string",
                                  "description": "Effect size with its unit, exactly as stated, or 'unstated'."},
                    "certainty": {"type": "string",
                                  "enum": ["meta_analysis", "controlled_trial", "single_arm", "observational",
                                           "case_report", "replicated_preclinical", "single_preclinical", "unstated"],
                                  "description": "Design tier of THIS finding, from the article."},
                    "original_study": {"type": "string", "description": "Original study named by the citing article: year, trial name or first author."},
                },
                "required": ["finding", "citation", "study_type", "evidence", "basis", "system", "population", "n",
                             "direction", "magnitude", "certainty"],
            },
        },
        "summary_markdown": {"type": "string",
                             "description": "Written LAST: 3-7 cited bullets built only from evidence_table rows."},
    },
    "required": ["answer_first", "summary_markdown", "answer_markdown", "conflicts", "insufficient_evidence", "evidence_table"],
}


def _review_tag(chunk: dict) -> str:
    """Marks a review article, so an attributed finding is labelled "(reported in review)" only when it is one."""
    return " REVIEW ARTICLE" if "review" in (chunk.get("article_study_types") or []) else ""


def section_label(section: str | None, section_title: str | None = None) -> str:
    """Readable section name for a citation key: the article's own heading, else the section kind in title case."""
    sec = (section_title or "").strip() or (section or "").strip() or "Text"
    return sec if any(ch.isupper() for ch in sec) else sec.title()


def cite_key(chunk: dict) -> str:
    sec = section_label(chunk.get("section"), chunk.get("section_title"))
    sec = sec.replace("]", ")").replace("[", "(")[:60]
    return f"[PMID:{chunk['pmid']} §{sec}]"


def build_context(chunks: list[dict], facts: list[dict]) -> str:
    """Complete articles first, each whole and in document order; then ranked passages from further articles."""
    labels = dict(GROUP_ORDER)
    parts: list[str] = []
    full = [c for c in chunks if c.get("full_article")]
    rest = [c for c in chunks if not c.get("full_article")]

    if full:
        by_pmid: dict[str, list[dict]] = defaultdict(list)
        for c in full:
            by_pmid[c["pmid"]].append(c)
        parts.append("## Complete articles\nThe whole text of each article follows, section by section, in the order "
                     "the authors wrote it. Account for every study each one reports.")
        for pmid, cs in by_pmid.items():
            a = cs[0]
            ft = "" if a.get("article_full_text", a.get("full_text_available", True)) else " ABSTRACT ONLY"
            types = [labels.get(t, t) for t in dict.fromkeys(c.get("study_type") for c in cs) if t and t != "other"]
            head = (f"### COMPLETE ARTICLE PMID:{pmid}{ft}{_review_tag(a)} — "
                    f"{a.get('article_title') or ''} ({a.get('article_year') or 'n.d.'})")
            if types:
                head += f"\nStudies in this article: {', '.join(types)}"
            parts.append(head)
            for c in cs:
                parts.append(f"{cite_key(c)}\n{c['text']}")

    if rest:
        groups: dict[str, list[dict]] = defaultdict(list)
        for c in rest:
            groups[c.get("study_type") or "other"].append(c)
        parts.append("## Further passages from other articles (extracts, not whole articles)")
        for key, label in GROUP_ORDER:
            if not groups.get(key):
                continue
            parts.append(f"### {label} evidence")
            for c in groups[key]:
                ft = "" if c.get("article_full_text", c.get("full_text_available", True)) else " ABSTRACT ONLY"
                parts.append(f"{cite_key(c)}{ft}{_review_tag(c)} {c.get('article_title') or ''} "
                             f"({c.get('article_year') or 'n.d.'})\n{c['text']}")

    if facts:
        parts.append("## Summary findings from these same articles (cite the key shown)")
        for f in facts:
            bits = [f"{f['source']} -{f['rel']}-> {f['target']}"]
            for k in ("direction", "effect_size", "p_value", "study_type"):
                if f.get(k):
                    bits.append(f"{k}={f[k]}")
            sec = (f.get("chunk_id") or "::").split(":")[1] if f.get("chunk_id") else "?"
            ft = " ABSTRACT ONLY" if f.get("full_text_available") is False else ""
            parts.append(f"- {'; '.join(bits)} [PMID:{f['pmid']} §{section_label(sec)}]{ft}")
    return "\n\n".join(parts)


def user_prompt(question: str, context: str, history: list[dict] | None = None,
                standalone: str | None = None, plan: str = "") -> str:
    """history: earlier turns of this conversation ({question, answer}); context for follow-ups, never evidence."""
    head = ""
    if history:
        turns = "\n\n".join(f"Earlier question: {h['question']}\nEarlier answer (excerpt): {h['answer']}" for h in history)
        head = ("Earlier in this conversation (context only: do not cite it and do not repeat it; use it to understand "
                "what the new question refers to, and build on it without restating it):\n\n" + turns + "\n\n---\n\n")
    q = question if not standalone or standalone == question else f"{question}\n(Interpreted as: {standalone})"
    return f"{head}Question: {q}{plan}\n\nEvidence:\n\n{context}\n\nWrite the answer now."
