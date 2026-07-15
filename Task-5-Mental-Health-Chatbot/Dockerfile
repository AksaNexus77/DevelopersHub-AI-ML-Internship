# Lightweight image for the retrieval-demo backend, CLI, Streamlit app,
# and tests. Does NOT include torch/transformers (large) — for the real
# fine-tuning pipeline, build with `--build-arg INCLUDE_TRAINING=1` or
# install requirements.txt's training extras in a GPU environment.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir pandas scikit-learn streamlit pytest jupyter nbconvert

COPY src/ ./src/
COPY tests/ ./tests/
COPY notebooks/ ./notebooks/

RUN mkdir -p outputs data

EXPOSE 8501

CMD ["python", "-m", "src.main"]
