FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

# CPU-only torch keeps the image small; swap the index URL for a CUDA build if needed.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
COPY pyproject.toml README.md ./
COPY groundrag ./groundrag
RUN pip install ".[models]"

# Bake the retrieval models into the image so containers start without network access.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

RUN useradd --create-home app && chown -R app /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "groundrag.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
