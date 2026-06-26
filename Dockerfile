FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

RUN mkdir -p /app/data/resources /app/data/index /app/data/questions /app/data/flashcards /app/data/sessions /app/data/reviews /app/data/consent /app/data/exports

EXPOSE 7860

CMD ["uvicorn", "backend_main:app", "--host", "0.0.0.0", "--port", "7860"]
