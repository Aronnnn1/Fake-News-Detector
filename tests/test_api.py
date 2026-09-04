from unittest.mock import patch

from fastapi.testclient import TestClient

from src.server import app

client = TestClient(app)


def test_root():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "running" in resp.json()["message"]


def test_predict_text_wiring():
    # Mocks src.server.predict directly so this test doesn't require the
    # trained BERT+LightGBM model to be present -- it only checks that the
    # endpoint parses the request and returns whatever predict() gives back.
    with patch("src.server.predict", return_value=("fake", 0.87)) as mock_predict:
        resp = client.post("/predict_text", json={"text": "shocking news you won't believe", "title": "Wow"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "fake"
    assert body["probability"] == 0.87
    mock_predict.assert_called_once_with("shocking news you won't believe", "Wow")


def test_predict_url_wiring():
    with patch("src.server.predict_from_url", return_value={"label": "real", "probability": 0.6}) as mock_pfu:
        resp = client.get("/predict_url", params={"url": "https://example.com/article"})
    assert resp.status_code == 200
    assert resp.json()["label"] == "real"
    mock_pfu.assert_called_once_with("https://example.com/article")
