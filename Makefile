.PHONY: setup dev test lint up down start
setup:
	uv sync --extra dev

dev:
	uv run uvicorn study.main:create_app --factory --reload --host 127.0.0.1

test:
	uv run python -m pytest

lint:
	uv run ruff check study tests scripts

up:
	docker compose up --build -d

down:
	docker compose down

start:
	./start.sh
