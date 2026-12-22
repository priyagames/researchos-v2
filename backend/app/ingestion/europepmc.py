"""Europe PMC REST client: article metadata and open-access full-text JATS XML.

Ported from researchos_graphrag/sources/europepmc.py. Only Europe PMC's public REST API is used
(it mirrors PubMed metadata and PMC open-access full text); publisher sites are never fetched.
Raw responses are saved under data/raw/ (git-ignored) so the database can be rebuilt without
re-downloading: data/raw/<PMID>.json (metadata) and data/raw/<PMID>.xml (JATS).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"


class EuropePMC:
    def __init__(self, raw_dir: str | Path = "data/raw", email: str = "", timeout: float = 60, min_interval: float = 0.15):
        self.raw = Path(raw_dir)
        self.raw.mkdir(parents=True, exist_ok=True)
        self._http = httpx.Client(timeout=timeout, follow_redirects=True,
                                  headers={"User-Agent": f"ResearchOS/researchos-v2 ({email or 'no-contact'})"})
        self._min, self._last = min_interval, 0.0
        import threading
        self._lock = threading.Lock()

    def _get(self, url: str, **params) -> httpx.Response:
        with self._lock:  # polite rate limit shared by all worker threads
            wait = self._min - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
        r = None
        for attempt in range(5):
            try:
                r = self._http.get(url, params=params)
            except httpx.TransportError:
                time.sleep(2 ** attempt)
                continue
            self._last = time.time()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return r
        if r is None:
            raise RuntimeError(f"Europe PMC unreachable: {url}")
        r.raise_for_status()
        return r

    def metadata(self, pmid: str | None = None, pmcid: str | None = None, doi: str | None = None,
                 use_cache: bool = True) -> dict | None:
        key = pmid or pmcid or (doi or "").replace("/", "_")
        cache = self.raw / f"{key}.json"
        if use_cache and cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        q = f"EXT_ID:{pmid} AND SRC:MED" if pmid else (f"PMCID:{pmcid}" if pmcid else f'DOI:"{doi}"')
        r = self._get(f"{BASE}/search", query=q, format="json", resultType="core", pageSize=1)
        r.raise_for_status()
        res = r.json().get("resultList", {}).get("result", [])
        if not res:
            return None
        rec = res[0]
        out = self.raw / f"{rec.get('pmid') or key}.json"
        out.write_text(json.dumps(rec), encoding="utf-8")
        return rec

    def batch_metadata(self, pmids: list[str], use_cache: bool = True) -> dict[str, dict]:
        """Fetch core metadata for a batch of PMIDs and reuse the existing disk cache."""
        unique = list(dict.fromkeys(str(pmid) for pmid in pmids if pmid and str(pmid).isdigit()))
        uncached = [
            pmid for pmid in unique
            if not use_cache or not (self.raw / f"{pmid}.json").exists()
        ]
        if uncached:
            query = " OR ".join(f"EXT_ID:{pmid}" for pmid in uncached)
            r = self._get(f"{BASE}/search", query=query, format="json", resultType="core", pageSize=max(1, len(uncached)))
            r.raise_for_status()
            for rec in r.json().get("resultList", {}).get("result", []):
                pmid = str(rec.get("pmid") or "")
                if pmid:
                    (self.raw / f"{pmid}.json").write_text(json.dumps(rec), encoding="utf-8")
        out: dict[str, dict] = {}
        for pmid in unique:
            path = self.raw / f"{pmid}.json"
            if path.exists():
                out[pmid] = json.loads(path.read_text(encoding="utf-8"))
        return out

    def fulltext_xml(self, pmcid: str, pmid: str, use_cache: bool = True) -> str | None:
        path = self.raw / f"{pmid}.xml"
        if use_cache and path.exists():
            return path.read_text(encoding="utf-8")
        r = self._get(f"{BASE}/{pmcid}/fullTextXML")
        if r.status_code != 200 or "<article" not in r.text[:5000]:
            return None
        path.write_text(r.text, encoding="utf-8")
        return r.text

    def close(self) -> None:
        self._http.close()


def record_fields(rec: dict) -> dict:
    """Normalise the Europe PMC 'core' record into the article document fields."""
    year = rec.get("pubYear")
    authors = [a.get("fullName") for a in (rec.get("authorList") or {}).get("author", []) if a.get("fullName")]
    mesh = [m.get("descriptorName") for m in (rec.get("meshHeadingList") or {}).get("meshHeading", []) if m.get("descriptorName")]
    import re
    return {
        "pmid": rec.get("pmid"), "pmcid": rec.get("pmcid"), "doi": (rec.get("doi") or "").lower() or None,
        "title": re.sub(r"<[^>]+>", "", rec.get("title") or "").strip(),
        "abstract": re.sub(r"<[^>]+>", " ", rec.get("abstractText") or "").strip(),
        "journal": ((rec.get("journalInfo") or {}).get("journal") or {}).get("title"),
        "year": int(year) if year and str(year).isdigit() else None,
        "authors": authors, "mesh_terms": mesh,
        "pub_types": (rec.get("pubTypeList") or {}).get("pubType", []),
        "license": rec.get("license"), "is_open_access": rec.get("isOpenAccess") == "Y",
    }
