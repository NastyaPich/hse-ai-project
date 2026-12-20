from time import perf_counter
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from service.auth import issue_token, require_admin
from service.db import Prediction, get_db
from service.inference import VERSION, predict_price
from service.schemas import Deleted, Forecast, Health, Info, Property, Stats, Token

router = APIRouter()
DB = Annotated[Session, Depends(get_db)]
protected = [Depends(require_admin)]
router.add_api_route("/token", issue_token, methods=["POST"], response_model=Token,
                     responses={401: {"description": "Неверные учётные данные"}})


@router.get("/info")
def info() -> Info:
    return Info(purpose="Оценка цены продажи жилья в Лондоне", model=VERSION,
                currency="GBP", training_period="1995–2023")


@router.get("/health", responses={503: {"description": "База данных недоступна"}})
def health(db: DB) -> Health:
    try:
        db.scalar(select(Prediction.id).limit(1))
    except SQLAlchemyError:
        raise HTTPException(503, "База данных не готова") from None
    return Health(status="ok")


@router.post("/forward", status_code=201, responses={400: {"description": "Численно непредставимый прогноз"}})
def forward(body: Property, request: Request, db: DB) -> Forecast:
    started = perf_counter()
    try:
        price = predict_price(request.app.state.model, body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    result = Prediction(price_gbp=price, model_version=VERSION,
                        latency_ms=(perf_counter() - started) * 1000)
    db.add(result)
    db.commit()
    db.refresh(result)
    return Forecast.model_validate(result)


@router.get("/history", dependencies=protected, responses={401: {"description": "Требуется JWT"}})
def history(db: DB, limit: Annotated[int, Query(ge=1, le=100)] = 20,
            offset: Annotated[int, Query(ge=0)] = 0,
            min_price: Annotated[float | None, Query(ge=0)] = None) -> list[Forecast]:
    query = select(Prediction)
    if min_price is not None:
        query = query.where(Prediction.price_gbp >= min_price)
    records = db.scalars(query.order_by(Prediction.id.desc()).offset(offset).limit(limit))
    return [Forecast.model_validate(row) for row in records]


@router.get("/history/{record_id}", dependencies=protected,
            responses={401: {"description": "Требуется JWT"}, 404: {"description": "Запись не найдена"}})
def history_item(record_id: Annotated[int, Path(gt=0)], db: DB) -> Forecast:
    row = db.get(Prediction, record_id)
    if row is None:
        raise HTTPException(404, "Запись не найдена")
    return Forecast.model_validate(row)


@router.get("/stats", dependencies=protected, responses={401: {"description": "Требуется JWT"}})
def stats(db: DB) -> Stats:
    samples = list(db.scalars(select(Prediction.latency_ms)))
    if not samples:
        return Stats(count=0, p50_ms=None, p95_ms=None, p99_ms=None)
    p50, p95, p99 = np.percentile(samples, [50, 95, 99])
    return Stats(count=len(samples), p50_ms=float(p50), p95_ms=float(p95), p99_ms=float(p99))


@router.delete("/history", dependencies=protected, responses={401: {"description": "Требуется JWT"}})
def delete_history(db: DB) -> Deleted:
    # RETURNING поддерживается PostgreSQL и SQLite 3.35+; считаем фактически удалённые записи.
    ids = db.scalars(delete(Prediction).returning(Prediction.id))
    count = sum(1 for _ in ids)
    db.commit()
    return Deleted(deleted=count)
