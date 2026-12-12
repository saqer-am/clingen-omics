FROM python:3.11-slim

WORKDIR /app
ENV CLINGEN_HOME=/app

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/

RUN pip install --no-cache-dir -e ".[dev,studio]"

EXPOSE 8000

ENTRYPOINT ["clingen"]
CMD ["audit-leakage"]
