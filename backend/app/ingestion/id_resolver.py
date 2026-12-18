"""Turn a spreadsheet row into PMID / PMCID / DOI (Addendum A2).

1. `parse_link` pulls identifiers out of PubMed, PMC, Europe PMC and doi.org links (and bare DOIs).
   Other publisher URLs are only searched for an embedded DOI; publisher sites are never fetched.
2. `IdResolver.fill` completes missing identifiers with the NCBI PMC ID Converter and Europe PMC
   REST search (DOI:"...", EXT_ID, PMCID). Network calls are optional so the offline check still works.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import unquote

log = logging.getLogger(__name__)

PUBMED_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{1,9})", re.I)
PMC_RE = re.compile(r"(?:ncbi\.nlm\.nih\.gov/pmc/articles|pmc\.ncbi\.nlm\.nih\.gov/articles)/(PMC\d+)", re.I)
EPMC_MED_RE = re.compile(r"europepmc\.org/(?:article|abstract)/MED/(\d{1,9})", re.I)
EPMC_PMC_RE = re.compile(r"europepmc\.org/(?:article/PMC|articles)/(PMC\d+)", re.I)
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>?#]+)", re.I)

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
IDCONV = "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/"


@dataclass
class Ids:
    pmid: str | None = None
    pmcid: str | None = None
    doi: str | None = None
    via: list[str] = field(default_factory=list)

    def merge(self, other: Ids, how: str) -> None:
        for k in ("pmid", "pmcid", "doi"):
            if not getattr(self, k) and getattr(other, k):
                setattr(self, k, getattr(other, k))
                self.via.append(f"{k}:{how}")


def clean_pmid(v: str | None) -> str | None:
    v = (v or "").strip()
    return v if v.isdigit() else None


def clean_pmcid(v: str | None) -> str | None:
    v = (v or "").strip().upper()
    if v.isdigit():
        v = "PMC" + v
    return v if re.fullmatch(r"PMC\d+", v) else None


def clean_doi(v: str | None) -> str | None:
    if not v:
        return None
    m = DOI_RE.search(unquote(v))
    return m.group(1).rstrip(".,;)").lower() if m else None


def parse_link(url: str) -> Ids:
    ids = Ids()
    if m := PUBMED_RE.search(url):
        ids.pmid = m.group(1)
    elif m := EPMC_MED_RE.search(url):
        ids.pmid = m.group(1)
    if m := PMC_RE.search(url) or EPMC_PMC_RE.search(url):
        ids.pmcid = m.group(1).upper()
    if not ids.pmid and not ids.pmcid:
        ids.doi = clean_doi(url)
    return ids


def ids_from_row(pmid: str | None, pmcid: str | None, doi: str | None, links: list[str]) -> Ids:
    ids = Ids(clean_pmid(pmid), clean_pmcid(pmcid), clean_doi(doi))
    for link in links:
        ids.merge(parse_link(link), "link")
    return ids


class ServiceUnavailable(RuntimeError):
    """Europe PMC / NCBI kept failing (5xx, 429, network). The answer is unknown, not "no full text"."""


RETRY_STATUS = (429, 500, 502, 503, 504)


class IdResolver:
    """Fills gaps through public APIs. Polite: throttled, retried, identified by contact email."""

    def __init__(self, email: str = "", ncbi_api_key: str = "", timeout: float = 15, min_interval: float = 0.34,
                 attempts: int = 4):
        import httpx
        self._http = httpx.Client(timeout=timeout, follow_redirects=True,
                                  headers={"User-Agent": f"ResearchOS/researchos-v2 ({email or 'no-contact'})"})
        self.email, self.key = email, ncbi_api_key
        self._min, self._last = (0.11 if ncbi_api_key else min_interval), 0.0
        self.attempts = attempts

    def get(self, url: str, **params):
        wait = self._min - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = None
        for attempt in range(self.attempts):  # backoff 1, 2, 4 s ... before giving up
            try:
                r = self._http.get(url, params=params)
            except Exception:
                r = None
            self._last = time.time()
            if r is None or r.status_code in RETRY_STATUS:
                if attempt < self.attempts - 1:
                    time.sleep(min(30, 2 ** attempt))
                continue
            return r
        raise ServiceUnavailable(f"{url.split('?')[0]} unavailable ({r.status_code if r is not None else 'network'})")

    def idconv(self, ident: str) -> Ids:
        params = {"ids": ident, "format": "json", "tool": "researchos-v2"}
        if self.email:
            params["email"] = self.email
        try:
            r = self.get(IDCONV, **params)
        except ServiceUnavailable:
            return Ids()  # optional enrichment; Europe PMC is asked next
        if r.status_code != 200:
            return Ids()
        rec = (r.json().get("records") or [{}])[0]
        if rec.get("status") == "error":
            return Ids()
        return Ids(clean_pmid(rec.get("pmid")), clean_pmcid(rec.get("pmcid")), clean_doi(rec.get("doi")))

    def epmc_search(self, query: str) -> dict | None:
        r = self.get(f"{EPMC}/search", query=query, format="json", resultType="core", pageSize=1)
        if r.status_code != 200:
            return None
        res = r.json().get("resultList", {}).get("result", [])
        return res[0] if res else None

    def epmc_record(self, ids: Ids) -> dict | None:
        if ids.pmid:
            q = f"EXT_ID:{ids.pmid} AND SRC:MED"
        elif ids.pmcid:
            q = f"PMCID:{ids.pmcid}"
        elif ids.doi:
            q = f'DOI:"{ids.doi}"'
        else:
            return None
        return self.epmc_search(q)

    def fill(self, ids: Ids) -> tuple[Ids, dict | None]:
        if not (ids.pmid and ids.pmcid) and (ids.pmid or ids.pmcid or ids.doi):
            ids.merge(self.idconv(ids.pmid or ids.pmcid or ids.doi), "idconv")
        rec = self.epmc_record(ids)
        if rec:
            ids.merge(Ids(clean_pmid(rec.get("pmid")), clean_pmcid(rec.get("pmcid")), clean_doi(rec.get("doi"))), "europepmc")
        return ids, rec

    def has_fulltext_xml(self, pmcid: str) -> bool:
        r = self.get(f"{EPMC}/{pmcid}/fullTextXML")
        return r.status_code == 200 and "<article" in r.text[:5000]

    def close(self) -> None:
        self._http.close()
