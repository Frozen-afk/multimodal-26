FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libreoffice-impress fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY study ./study
RUN pip install --no-cache-dir uv && uv sync --frozen --extra video --no-dev
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home study && mkdir -p /app/data && chown -R study:study /app
USER study
EXPOSE 8000
CMD ["uvicorn", "study.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
