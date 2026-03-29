from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "openai_configured" in body


def test_list_documents_empty_ok():
    r = client.get("/api/documents")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
