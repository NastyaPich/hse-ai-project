import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from sqlalchemy import create_engine

from service.auth import secret
from service.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    secret()
    for name in ("ADMIN_USERNAME", "ADMIN_PASSWORD"):
        if not os.getenv(name):
            raise RuntimeError(f"{name} is required")
    model_path = Path(os.getenv("MODEL_PATH", "models/service_ridge.joblib"))
    app.state.model = joblib.load(model_path)
    app.state.engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    try:
        yield
    finally:
        app.state.engine.dispose()


app = FastAPI(title="Оценка жилья в Лондоне", version="0.1.0", lifespan=lifespan)
app.include_router(router)
