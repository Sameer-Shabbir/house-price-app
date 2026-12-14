import pytest
from fastapi.testclient import TestClient

from app.main import app

VALID = dict(med_inc=8.3, house_age=41, ave_rooms=6.9,
             ave_bedrms=1, population=322, ave_occup=2.5,
             latitude=37.88, longitude=-122.23)


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_prediction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    assert r.json()["estimated_price"] > 0


@pytest.mark.parametrize("age,status", [
    (0, 422), (1, 200), (100, 200), (101, 422), ("41", 422)])
def test_age(client, age, status):
    r = client.post("/predict", json={**VALID, "house_age": age})
    assert r.status_code == status


def test_missing(client):
    data = VALID.copy(); del data["longitude"]
    assert client.post("/predict", json=data).status_code == 422


def test_extra(client):
    assert client.post("/predict", json={**VALID, "x": 1}).status_code == 422
