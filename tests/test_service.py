from pathlib import Path

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect

from service.main import app

HOUSE = {
    "floorAreaSqM": 80, "bedrooms": 2, "bathrooms": 1, "livingRooms": 1,
    "sale_year": 2024, "sale_month": 5, "pt_group": "Flat", "tenure": "Leasehold",
    "currentEnergyRating": "C", "outcode": "SE1",
}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database_url = f"sqlite:///{tmp_path / 'history.sqlite3'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("JWT_SECRET", "random-for-tests-only-123456789012345")
    monkeypatch.setenv("ADMIN_USERNAME", "test-user")
    monkeypatch.setenv("ADMIN_PASSWORD", "test-password")
    command.upgrade(Config("alembic.ini"), "head")
    with TestClient(app) as client:
        yield client


def test_info_and_health(client: TestClient) -> None:
    result = client.get("/info")
    assert result.status_code == 200
    assert result.json()["currency"] == "GBP"
    assert result.json()["model"] == "checkpoint3-ridge-alpha1000"
    assert client.get("/health").json() == {"status": "ok"}


def test_validation_and_jwt(client: TestClient) -> None:
    assert client.post("/forward", json={**HOUSE, "floorAreaSqM": -2}).status_code == 422
    assert client.get("/history").status_code == 401
    assert client.delete("/history", headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.post("/token", data={"username": "test-user", "password": "wrong"}).status_code == 401
    result = client.post("/token", data={"username": "test-user", "password": "test-password"})
    encoded = result.json()["access_token"]
    payload = jwt.decode(encoded, options={"verify_signature": False})
    payload["sub"] = "someone-else"
    token = jwt.encode(payload, "random-for-tests-only-123456789012345", algorithm="HS256")
    assert client.delete("/history", headers={"Authorization": f"Bearer {token}"}).status_code == 403


def test_prediction_history_workflow(client: TestClient) -> None:
    token = client.post("/token", data={"username": "test-user", "password": "test-password"})
    headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
    result = client.post("/forward", json=HOUSE)
    assert result.status_code == 201
    record = result.json()
    assert 50_000 < record["price_gbp"] < 5_000_000
    assert client.get(f"/history/{record['id']}", headers=headers).json() == record
    assert client.get("/history", headers=headers, params={"limit": 1}).json() == [record]
    assert client.get("/history", headers=headers, params={"offset": 1}).json() == []
    stats = client.get("/stats", headers=headers).json()
    assert stats["count"] == 1 and stats["p95_ms"] == record["latency_ms"]
    assert client.delete("/history", headers=headers).json() == {"deleted": 1}
    assert client.get(f"/history/{record['id']}", headers=headers).status_code == 404


def test_migration_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = f"sqlite:///{tmp_path / 'schema.sqlite3'}"
    monkeypatch.setenv("DATABASE_URL", url)
    config = Config("alembic.ini")
    command.upgrade(config, "head")
    engine = create_engine(url)
    assert "predictions" in inspect(engine).get_table_names()
    command.downgrade(config, "base")
    assert "predictions" not in inspect(engine).get_table_names()
    command.upgrade(config, "head")
    assert "predictions" in inspect(engine).get_table_names()
    engine.dispose()
