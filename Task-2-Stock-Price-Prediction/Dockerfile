FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY notebooks/ ./notebooks/

RUN mkdir -p data outputs/figures outputs/report

CMD ["python", "-m", "src.main", "--ticker", "AAPL", "--period", "2y"]
