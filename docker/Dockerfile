FROM python:3.13-slim-bookworm AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp/mentor
WORKDIR /app
RUN groupadd --gid 10001 mentor && useradd --uid 10001 --gid mentor --no-create-home mentor \
    && install -d -o mentor -g mentor -m 0770 /data
COPY pyproject.toml .
COPY src/code_mentor/__init__.py src/code_mentor/
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -e '.[all]'
COPY src/ src/
USER mentor
CMD ["python", "-m", "uvicorn", "code_mentor.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM api AS tests
COPY docs/ docs/
COPY evals/ evals/
COPY tests/ tests/
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs"]

FROM node:24-bookworm-slim AS browser
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends chromium python3 \
    && rm -rf /var/lib/apt/lists/* \
    && npm install --no-audit --no-fund --no-save playwright-core@1.65.2
COPY tests/e2e/browser.cjs tests/e2e/
COPY evals/synthetic/stories.toml evals/synthetic/
ENV HOME=/tmp/browser CHROMIUM_PATH=/usr/bin/chromium
USER node
ENTRYPOINT ["node", "tests/e2e/browser.cjs"]
