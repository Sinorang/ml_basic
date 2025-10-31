# Dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 의존성
COPY requirements.txt .
RUN pip install -r requirements.txt

# 모델 학습 & 저장(빌드 타임)
COPY train_model.py .
RUN python train_model.py

# API 서버
COPY api.py .
EXPOSE 8080

# 헬스/런타임 환경 변수(선택)
ENV APP_NAME=ml-dummy-api \
    MODEL_PATH=/app/model.pkl \
    MODEL_META_PATH=/app/model_meta.json

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]