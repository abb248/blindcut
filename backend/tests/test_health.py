from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_health_ok(monkeypatch):
    monkeypatch.setattr(
        main,
        "fetch_db_health",
        lambda: {
            "connected": True,
            "database": "postgres",
            "pgvector": "0.8.2",
            "categories_count": 8,
            "titles_count": 0,
        },
    )
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"]["pgvector"] == "0.8.2"
    assert body["database"]["categories_count"] == 8


def test_health_returns_503_when_db_down(monkeypatch):
    def _boom():
        raise RuntimeError("connection refused")

    monkeypatch.setattr(main, "fetch_db_health", _boom)
    resp = client.get("/api/health")
    assert resp.status_code == 503


def test_categories_returns_ordered_list(monkeypatch):
    monkeypatch.setattr(
        main,
        "fetch_categories",
        lambda: [
            {
                "id": "patience_pacing",
                "label_tr": "Sabır ve Kurgu Hızı",
                "label_en": "Patience & Pacing",
                "description": "Slow-burn tolerance vs instant kinetic pacing",
                "axis_index": 0,
                "weight": 1.0,
            }
        ],
    )
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    assert resp.json()["categories"][0]["id"] == "patience_pacing"
