FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/

RUN mkdir -p outputs

# Run the scripted demo by default (works with or without API keys).
# Override with `docker compose run chatbot-cli python -m src.cli` for
# an interactive session.
CMD ["python", "-m", "src.main"]
