"""Map extracted entities to stable identifiers before they are MERGEd into Neo4j.

Sources (free, public, no licence key):
- Drug        -> RxNorm (NLM RxNav `rxcui.json?name=`, normalised search), MeSH as a fallback
- Gene        -> HGNC (rest.genenames.org, by symbol then alias/previous symbol)
- Condition, Outcome, Biomarker, Pathway -> MeSH descriptor (NLM id.nlm.nih.gov lookup, exact then contains)
UMLS needs an approved UMLS licence and API key, so it is not called (TODO in PR).

The node id is the best external id ("RXNORM:1545653", "HGNC:1076", "MESH:D006333") or, when nothing
matches, a deterministic local id ("LOCAL:condition:cardiac fibrosis"). Lookups are cached in the
Mongo collection `entity_cache` so re-ingestion makes no repeat calls. With NORMALIZE_ONLINE off
(tests, offline runs) only local ids are produced. Synonyms are kept on the node.
"""
from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from .extractor import EntityX, norm

log = logging.getLogger(__name__)

RXNAV = "https://rxnav.nlm.nih.gov/REST/rxcui.json"
HGNC = "https://rest.genenames.org"
MESH = "https://id.nlm.nih.gov/mesh/lookup/descriptor"


# Names that no controlled vocabulary can resolve: study-specific constructs ("DSS/PB@BSP",
# "Atorvastatin-pretreated mesenchymal stem cell-derived extracellular vesicles"), made-up abbreviations and
# long descriptive phrases. Each one costs 2-4 HTTP round trips to NLM before failing, and across a few hundred
# articles that is a large share of ingestion time, so they go straight to a local id.
MAX_LOOKUP_CHARS = 60
MAX_LOOKUP_WORDS = 8


def worth_lookup(name: str) -> bool:
    """Conservative: only skip what a vocabulary could not plausibly hold. A wrong skip costs a local id, which
    is the same result the lookup would have returned anyway for these names."""
    n = (name or "").strip()
    return bool(n) and len(n) <= MAX_LOOKUP_CHARS and len(n.split()) <= MAX_LOOKUP_WORDS and "@" not in n


def local_id(e: EntityX) -> str:
    """Empty id for a name with no normalised form: the writer skips those rather than merging them together."""
    n = norm(e.name)
    return f"LOCAL:{e.label.lower()}:{n}" if n else ""


class Normalizer:
    def __init__(self, cache_coll=None, online: bool | None = None, timeout: float = 15):
        self.cache = cache_coll
        self.online = (os.getenv("NORMALIZE_ONLINE", "1") == "1") if online is None else online
        self._http = None
        if self.online:
            import httpx
            self._http = httpx.Client(timeout=timeout, headers={"Accept": "application/json",
                                                                "User-Agent": "ResearchOS/researchos-v2"})
        self._mem: dict[str, dict] = {}

    def _get(self, url: str, **params) -> Any | None:
        for attempt in range(3):
            try:
                r = self._http.get(url, params=params)
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
                return r.json() if r.status_code == 200 else None
            except Exception:
                time.sleep(1)
        return None

    # --- per-vocabulary lookups ---
    def rxnorm(self, name: str) -> dict | None:
        data = self._get(RXNAV, name=name, search=2)
        ids = ((data or {}).get("idGroup") or {}).get("rxnormId") or []
        return {"id": f"RXNORM:{ids[0]}", "rxnorm": ids[0]} if ids else None

    def hgnc(self, symbol: str) -> dict | None:
        sym = symbol.strip().upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9\-]{0,14}", sym):
            return None
        for field in ("symbol", "alias_symbol", "prev_symbol"):
            data = self._get(f"{HGNC}/fetch/{field}/{sym}")
            docs = ((data or {}).get("response") or {}).get("docs") or []
            if docs:
                d = docs[0]
                return {"id": d["hgnc_id"], "hgnc": d["hgnc_id"], "symbol": d.get("symbol")}
        return None

    def mesh(self, name: str, contains: bool = True) -> dict | None:
        for match in (("exact", "contains") if contains else ("exact",)):
            data = self._get(MESH, label=name, match=match, limit=3)
            if data:
                best = data[0]
                ui = best["resource"].rsplit("/", 1)[-1]
                if match == "contains" and norm(best.get("label")) not in norm(name) and norm(name) not in norm(best.get("label")):
                    continue
                return {"id": f"MESH:{ui}", "mesh_id": ui, "mesh_label": best.get("label")}
        return None

    def _lookup(self, e: EntityX) -> dict:
        if e.label == "Population" or not self.online:
            return {}
        names = [n for n in (e.name, *e.synonyms[:1]) if worth_lookup(n)]
        for i, n in enumerate(names):
            if e.label == "Drug":
                hit = self.rxnorm(n) or self.mesh(n, contains=i == 0)
            elif e.label == "Gene":
                hit = self.hgnc(n)
            else:
                hit = self.mesh(n, contains=i == 0)
            if hit:
                return hit
        return {}

    def normalize(self, e: EntityX) -> EntityX:
        key = f"{e.label}:{norm(e.name)}"
        hit = self._mem.get(key)
        if hit is None and self.cache is not None:
            doc = self.cache.find_one({"_id": key})
            hit = doc.get("hit") if doc else None
        if hit is None:
            hit = self._lookup(e)
            self._mem[key] = hit
            if self.cache is not None and self.online:
                self.cache.update_one({"_id": key}, {"$set": {"hit": hit}}, upsert=True)
        e.id = hit.get("id") or local_id(e)
        e.xrefs = {k: v for k, v in hit.items() if k != "id"}
        if e.label == "Gene" and hit.get("symbol") and hit["symbol"] != e.name:
            e.synonyms.append(e.name)
            e.name = hit["symbol"]
        return e

    def normalize_all(self, entities: list[EntityX], workers: int = 6) -> list[EntityX]:
        """Lookups are network-bound, so they run in parallel (results are cached per entity)."""
        if not self.online or len(entities) < 2:
            return [self.normalize(e) for e in entities]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="normalize") as pool:
            return list(pool.map(self.normalize, entities))
