"""Golden expected answers: parse the question library's "Expected answer" text and score key-point coverage.

The companion PDF ("Cardiovascular Research Question Library — 100 Questions with Expected Answers") lists, per
library number, a short expected-answer framework. Each framework is split into key points (e.g. "eNOS–NO–cGMP",
"PI3K–AKT", "permeability"); a key point counts as covered when most of its distinctive terms appear in the text
being scored. Scoring is plain keyword matching: free, deterministic and explainable. It is a coverage signal for
tuning, not a judgement of correctness; scientists still give the verdict.

Two coverages are reported per question:
- retrieved: key points present in the passages + graph facts given to Claude (did search find it?)
- answer:    key points present in Claude's answer (did the answer use it?)
A point present in `retrieved` but missing in `answer` is a generation gap; missing in both is a search/corpus gap.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

ITEM_RE = re.compile(r"(?ms)^\s*(\d{1,3})\.\s+(.+?)\n\s*Expected answer:\s*(.+?)(?=^\s*\d{1,3}\.\s+\S|^\s*ResearchOS \||\Z)")
LEADS = re.compile(r"^(key|major|established|emerging|common|relevant|important)?\s*(pathways|mechanisms|areas|examples|"
                   r"features|drivers|targets)?\s*(include|includes|are|such as)\s+", re.I)
STOP = set("""a an and or the of in on to for with by from as at into via than then that this these those it its is are be
can may often commonly common include includes including such other others more most some many their
which while where when also both each between dependent depend depends vary varies across
signaling signalling signal pathway pathways axis activation levels""".split())
INSTRUCTION = re.compile(r"^(summari[sz]e|separate|distinguish|report|state|identify|compare|note|consider|use|"
                         r"check|verify|list|describe)\b", re.I)
GENERIC = {"excess", "effects", "injury", "context", "evidence", "data"}
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa", "μ": "mu"}
SYNONYMS = {
    "no": ["nitric oxide", " no "], "ros": ["reactive oxygen", "oxidative stress", "superoxide"],
    "nf kb": ["nf kappab", "nfkb", "nf kappa b", "nuclear factor kappa"], "pi3k": ["phosphoinositide 3 kinase"],
    "akt": ["protein kinase b", "pkb"], "mapk": ["erk", "p38", "jnk", "mitogen activated protein kinase"],
    "tgf beta": ["tgfb", "transforming growth factor beta", "tgf b"], "bmp": ["bone morphogenetic"],
    "bmpr": ["bmpr2", "bmprii", "bmpr 2"], "endothelin": ["et 1", "edn1", "et a", "et b"],
    "enos": ["nos3", "endothelial nitric oxide synthase"], "cgmp": ["cyclic gmp", "cyclic guanosine", "guanylate cyclase"],
    "permeability": ["barrier", "leak"], "vasoconstriction": ["vascular tone", "vasoconstrict", "vasospasm"],
    "adhesion molecules": ["vcam", "icam", "e selectin", "selectin"], "smad": ["smad2", "smad3"],
    "hfpef": ["preserved ejection fraction"], "sglt2": ["sodium glucose cotransporter 2", "gliflozin"],
    "rv": ["right ventricular", "right ventricle"], "lvef": ["ejection fraction", "lv ef"], "hf": ["heart failure"],
    "ecm": ["extracellular matrix"], "er": ["estrogen receptor", "esr1", "er alpha", "er beta"],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    for g, w in GREEK.items():
        s = s.replace(g, f" {w} ")
    s = s.lower().replace("–", " ").replace("—", " ").replace("-", " ").replace("/", " ")
    s = re.sub(r"[^a-z0-9+ ]+", " ", s)
    s = re.sub(r"\bkappa\s*b\b", "kb", s)  # NF-κB, NF-kappaB, NF-kappa B -> nf kb
    return " " + re.sub(r"\s+", " ", s).strip() + " "


def parse_golden_text(text: str) -> dict[int, dict]:
    """{library number: {"title", "expected"}} from the companion PDF's text."""
    out: dict[int, dict] = {}
    for m in ITEM_RE.finditer(text):
        num = int(m.group(1))
        expected = " ".join(m.group(3).split())
        out[num] = {"title": " ".join(m.group(2).split()), "expected": expected}
    return out


def read_golden(path: str | Path) -> dict[int, dict]:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        try:
            import pymupdf as fitz  # PyMuPDF (pip install ".[pdf]")
        except ImportError:  # older PyMuPDF
            import fitz
        with fitz.open(p) as doc:
            text = "\n".join(page.get_text() for page in doc)
    else:
        text = p.read_text(encoding="utf-8")
    return parse_golden_text(text)


def key_points(expected: str) -> list[str]:
    """Split an expected-answer framework into short key points."""
    points: list[str] = []
    for sent in re.split(r"(?<=[.;:])\s+", expected):
        sent = LEADS.sub("", sent.strip().rstrip("."))
        sent = re.sub(r"^(dysfunction|it|they|this)\s+(commonly\s+)?(reduces|increases|alters|causes|activates|"
                      r"promotes|drives)\s+", "", sent, flags=re.I)
        for part in re.split(r",\s*|\s+and\s+|\s+or\s+", sent):
            part = part.strip(" .;:()")
            if INSTRUCTION.match(part) or norm(part).strip() in GENERIC:
                continue
            words = [w for w in norm(part).split() if w not in STOP]
            if 1 <= len(words) <= 6 and len(" ".join(words)) >= 2:
                points.append(part)
    seen, uniq = set(), []
    for p in points:
        k = norm(p)
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def covered(point: str, text_norm: str) -> bool:
    terms = [w for w in norm(point).split() if w not in STOP]
    if not terms:
        return False
    hits = 0
    for t in terms:
        alts = [t] + SYNONYMS.get(t, [])
        if any(f" {norm(a).strip()} " in text_norm for a in alts):
            hits += 1
    # multi-word phrase synonyms (e.g. "adhesion molecules", "tgf beta")
    phrase = " ".join(terms)
    if phrase in SYNONYMS and any(f" {norm(a).strip()} " in text_norm for a in SYNONYMS[phrase]):
        return True
    return hits / len(terms) >= 0.6


def coverage(points: list[str], text: str) -> tuple[float | None, list[str]]:
    if not points:
        return None, []
    t = norm(text)
    missing = [p for p in points if not covered(p, t)]
    return round(1 - len(missing) / len(points), 3), missing


NOT_COVERED = re.compile(r"(?im)^[\s*_#>-]*not covered by the (retrieved )?evidence\b.*$")


def answer_body(answer: str) -> str:
    """The answer without its 'Not covered by the retrieved evidence' line(s): naming a gap is not covering it."""
    return NOT_COVERED.sub("", answer or "")


def declared_gaps(points: list[str], answer: str) -> list[str]:
    """Key points the answer explicitly says the evidence does not cover (honest gaps, not silent misses)."""
    lines = " ".join(m.group(0) for m in NOT_COVERED.finditer(answer or ""))
    t = norm(lines)
    return [p for p in points if lines and covered(p, t)]


def library_number(q_id: str) -> int | None:
    m = re.fullmatch(r"[Qq]?(\d{1,3})", (q_id or "").strip())
    return int(m.group(1)) if m else None
