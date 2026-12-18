
from fastapi.testclient import TestClient
from src import api

def test_predict(monkeypatch):
    class MockModel:
        def predict(self, X):
            return [1500.0] * len(X)

    monkeypatch.setattr(api, "model", MockModel())
    client = TestClient(api.app)
    response = client.post("/predict", json={"data": [{"latitude": 52.5, "longitude": 13.4, "accommodates": 2, "room_type": "Private room"}]})
    assert response.status_code == 200, response.text
    assert response.json() == {"predictions": [1500.0]}
