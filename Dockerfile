FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

RUN useradd --create-home --uid 10001 ragqa && chown -R ragqa:ragqa /app
USER ragqa

# Point this at a reachable Ollama for the real providers, or run the offline
# stubs with --embedding-provider hashing --llm-provider extractive.
ENV RAGQA_OLLAMA_BASE_URL=http://host.docker.internal:11434

ENTRYPOINT ["ragqa"]
CMD ["--help"]
