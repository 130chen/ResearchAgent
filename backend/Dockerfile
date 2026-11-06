FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Build context is the repo root (docker-compose.backend.yml sets context: .),
# so this installs the one root pyproject.toml, which packages both
# research_agent (the agent engine) and backend (the FastAPI shell).
COPY pyproject.toml README.md ./
COPY backend/ backend/
COPY frontend/ frontend/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 && \
    pip install --no-cache-dir ".[research]"

EXPOSE 8001

CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8001"]
