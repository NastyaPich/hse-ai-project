FROM python:3.12-slim AS dependencies
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN --mount=type=bind,source=requirements-service.txt,target=/tmp/requirements.txt \
    --mount=type=secret,id=pip_ca \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM dependencies AS training
RUN --mount=type=bind,source=.,target=/source \
    --mount=type=tmpfs,target=/tmp/processed \
    cd /source && python src/build_dataset.py --out-dir /tmp/processed && \
    python -m service.train --train /tmp/processed/train_final.csv --output /app/models/service_ridge.joblib

FROM dependencies AS runtime
RUN --mount=type=bind,source=.,target=/source \
    --mount=type=bind,from=training,source=/app/models,target=/trained \
    useradd --system --user-group app && cp -r /source/service /source/migrations /source/alembic.ini . && \
    chmod -R a+rX service migrations && chmod a+r alembic.ini && \
    install -D -m 644 /trained/service_ridge.joblib models/service_ridge.joblib
USER app
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn service.main:app --host 0.0.0.0 --port 8000"]
