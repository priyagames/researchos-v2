"""API: auth, CSRF header, uploads, ingest job, articles, ask."""
from __future__ import annotations

import base64
import io
import time

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.ingestion.pipeline import Ingestor

from test_units import _workbook

AUTH = {"Authorization": "Basic " + base64.b64encode(b"ros:pw").decode(), "X-ROS-Request": "1"}


@pytest.fixture
def client(svc):
    app = create_app(svc, password="pw", require_password=True)
    with TestClient(app) as c:
        yield c


def wait_job(client, job_id, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/ingest/{job_id}", headers=AUTH).json()
        if j["status"] in ("done", "failed", "interrupted"):
            return j
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_refuses_to_start_without_password_on_render(svc):
    with pytest.raises(RuntimeError):
        create_app(svc, password="", require_password=True)


def test_auth_and_csrf(client):
    assert client.get("/healthz").json() == {"ok": True}
    assert client.get("/api/stats").status_code == 401
    assert client.get("/ingest", headers=AUTH).status_code == 200
    r = client.post("/api/ask", json={"question": "hello there"}, headers={"Authorization": AUTH["Authorization"]})
    assert r.status_code == 403  # missing X-ROS-Request
    assert "default-src 'self'" in client.get("/ingest", headers=AUTH).headers["content-security-policy"]


def test_upload_check_ingest_flow(client, svc, tmp_path, monkeypatch):
    p = tmp_path / "a.xlsx"
    _workbook(p)
    r = client.post("/api/uploads/articles", headers=AUTH, files={"file": ("a.xlsx", p.read_bytes())})
    assert r.status_code == 200 and r.json()["rows"] == 4
    assert client.post("/api/uploads/articles", headers=AUTH, files={"file": ("x.xlsx", io.BytesIO(b"nope"))}).status_code == 415
    job = client.post("/api/corpus-check", headers=AUTH, json={"offline": True}).json()["job_id"]
    j = wait_job(client, job)
    assert j["status"] == "done" and j["result"]["by_status"]["duplicate"] == 1
    job = client.post("/api/ingest", headers=AUTH, json={"pmids": ["900002"], "stages": ["parse", "embed", "graph"]}).json()["job_id"]
    assert wait_job(client, job)["status"] == "done"
    arts = client.get("/api/articles", headers=AUTH).json()
    assert arts["total"] == 1 and arts["items"][0]["ingest_status"] == "graphed"
    a = client.get("/api/articles/900002", headers=AUTH).json()
    assert a["chunks"] and "embedding" not in a["chunks"][0]
    assert client.get("/api/articles/../../etc", headers=AUTH).status_code in (400, 404)
    assert client.post("/api/ingest", headers=AUTH, json={"pmids": ["DROP TABLE"]}).status_code == 400
    stats = client.get("/api/stats", headers=AUTH).json()
    assert stats["articles_workbook"]["name"] == "a.xlsx"


def test_reports_path_is_restricted(client):
    assert client.get("/api/reports/..%2f..%2fetc%2fpasswd", headers=AUTH).status_code in (400, 404)
    assert client.get("/api/reports/secrets.env", headers=AUTH).status_code == 400


def _pdf(body: bytes = b"") -> bytes:
    return b"%PDF-1.4\n" + body + b"\n%%EOF"


def test_pdf_upload_identifies_the_article_and_feeds_ingestion(client, svc, monkeypatch, tmp_path):
    """A PDF is useless unless it is tied to the right article: by file name, else by what is printed inside."""
    from app.ingestion import pdf_store

    monkeypatch.setattr(pdf_store, "_pdf_text", lambda data, pages=2: "Some paper. PMID: 31535829. Methods...")
    r = client.post("/api/uploads/pdfs", headers=AUTH, files=[
        ("files", ("900002.pdf", _pdf(), "application/pdf")),          # named by PMID
        ("files", ("elsevier-S0140.pdf", _pdf(), "application/pdf")),  # PMID printed inside
        ("files", ("notes.txt", b"hello", "text/plain")),              # not a PDF
    ])
    assert r.status_code == 200, r.text
    by_name = {x["name"]: x for x in r.json()["results"]}
    assert by_name["900002.pdf"]["pmid"] == "900002" and by_name["900002.pdf"]["identified_by"] == "file name"
    assert by_name["elsevier-S0140.pdf"]["pmid"] == "31535829"
    assert by_name["notes.txt"]["ok"] is False and by_name["notes.txt"]["reason"] == "not a PDF"

    listed = client.get("/api/pdfs", headers=AUTH).json()["pdfs"]
    assert {p["pmid"] for p in listed} == {"900002", "31535829"}

    # the pipeline must find an uploaded PDF, not only one sitting in the pdfs folder
    assert pdf_store.path_for(svc.db, tmp_path, "900002").read_bytes().startswith(b"%PDF")
    assert pdf_store.path_for(svc.db, tmp_path, "404040") is None

    assert client.delete("/api/pdfs/900002", headers=AUTH).status_code == 200
    assert client.delete("/api/pdfs/900002", headers=AUTH).status_code == 404


def test_pdf_upload_reports_what_it_could_not_identify(client, monkeypatch):
    from app.ingestion import pdf_store
    monkeypatch.setattr(pdf_store, "_pdf_text", lambda data, pages=2: "A paper with no identifiers at all.")
    r = client.post("/api/uploads/pdfs", headers=AUTH,
                    files=[("files", ("paper.pdf", _pdf(), "application/pdf"))])
    res = r.json()["results"][0]
    assert res["ok"] is False and "rename the file" in res["reason"]


def test_ingest_can_target_just_the_pdf_articles(client, svc, monkeypatch):
    """The dashboard must be able to ingest only the articles that have a PDF, not the whole workbook."""
    from app.ingestion import pdf_store
    monkeypatch.setattr(pdf_store, "_pdf_text", lambda data, pages=2: "")
    client.post("/api/uploads/pdfs", headers=AUTH,
                files=[("files", ("900002.pdf", _pdf(), "application/pdf")),
                       ("files", ("900001.pdf", _pdf(), "application/pdf"))])
    listed = client.get("/api/pdfs", headers=AUTH).json()["pdfs"]
    pmids = [p["pmid"] for p in listed]
    assert sorted(pmids) == ["900001", "900002"]
    assert all(p["source"] == "uploaded" for p in listed)  # the list must account for every article in the count

    r = client.post("/api/ingest", headers=AUTH,
                    json={"pmids": pmids, "force": True, "allow_over_cap": True})
    assert r.status_code == 202, r.text
    job = client.get(f"/api/ingest/{r.json()['job_id']}", headers=AUTH).json()
    assert job["total"] == 2  # only the PDF articles, not the workbook


def test_pdf_list_covers_the_folder_too(client, svc, monkeypatch, tmp_path):
    """The button counts articles with a PDF from both sources, so the list has to show both or the number
    will not match what the user can see."""
    from app.ingestion import pdf_store
    monkeypatch.setattr(pdf_store, "_pdf_text", lambda data, pages=2: "")
    (tmp_path / "777777.pdf").write_bytes(_pdf())
    svc.settings.pdf_dir = str(tmp_path)
    client.post("/api/uploads/pdfs", headers=AUTH, files=[("files", ("900002.pdf", _pdf(), "application/pdf"))])
    rows = client.get("/api/pdfs", headers=AUTH).json()["pdfs"]
    assert {r["pmid"]: r["source"] for r in rows} == {"900002": "uploaded", "777777": "pdfs folder"}


def test_dashboard_ingestion_runs_articles_in_parallel(client, svc, monkeypatch):
    """run() defaults to one article at a time; the dashboard must not be three times slower than the CLI."""
    seen = {}
    real = Ingestor.run

    def spy(self, targets, *a, **kw):
        seen["workers"] = kw.get("workers")
        return real(self, targets, *a, **kw)

    monkeypatch.setattr(Ingestor, "run", spy)
    r = client.post("/api/ingest", headers=AUTH, json={"pmids": ["900002"], "allow_over_cap": True})
    assert r.status_code == 202
    client.get(f"/api/ingest/{r.json()['job_id']}", headers=AUTH)
    assert seen["workers"] == 3
