FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app/src MODEL_PATH=/app/artifacts/model.joblib
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY artifacts/model.joblib ./artifacts/model.joblib
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "eta_service.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
