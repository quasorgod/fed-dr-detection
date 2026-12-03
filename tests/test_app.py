"""Hospital app: screening endpoint, records, report page (untrained demo weights)."""
import importlib
import os

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _fundus():
    img = np.zeros((480, 520, 3), np.uint8)
    cv2.circle(img, (260, 240), 220, (40, 90, 200), -1)  # BGR orange retina
    cv2.circle(img, (330, 230), 30, (150, 210, 245), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("FEDDR_DATA", str(tmp_path))
    monkeypatch.setenv("FEDDR_CHECKPOINT", str(tmp_path / "missing.pt"))
    import app.server as srv
    importlib.reload(srv)
    return TestClient(srv.app)


def test_screen_record_report(client):
    r = client.post("/api/screen", files={"file": ("a.jpg", _fundus(), "image/jpeg")},
                    data={"patient_id": "P1", "eye": "R", "age": "60"})
    assert r.status_code == 200, r.text
    rec = r.json()
    assert 0 <= rec["grade"] <= 4 and abs(sum(rec["probs"]) - 1) < 1e-3
    assert rec["refer"] == (sum(rec["probs"][2:]) >= 0.5)
    assert {q["name"] for q in rec["quality"]} >= {"Resolution", "Focus"}
    assert client.get(f"/api/screenings/{rec['id']}/heatmap.jpg").status_code == 200
    assert client.get("/api/screenings?refer=false").json()["stats"]["total"] == 1
    assert "P1" in client.get(f"/report/{rec['id']}").text
    assert client.get("/api/info").json()["demo_model"] is True


def test_rejects_non_image(client):
    r = client.post("/api/screen", files={"file": ("a.txt", b"hello", "text/plain")}, data={"patient_id": "P"})
    assert r.status_code == 400
