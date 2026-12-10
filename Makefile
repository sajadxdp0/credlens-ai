.PHONY: install train report evals test lint format run demo docker-build docker-up clean

PY ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn

install:
	uv venv .venv
	uv pip install -e ".[dev]"

train:
	$(PY) -m app.train

report:
	$(PY) -m app.report

evals:
	$(PY) -m app.evals

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check app tests scripts
	$(PY) -m ruff format --check app tests scripts

format:
	$(PY) -m ruff check app tests scripts --fix
	$(PY) -m ruff format app tests scripts

run:
	$(UVICORN) app.main:app --host 0.0.0.0 --port 8000

demo:
	./scripts/demo.sh

docker-build:
	docker build -t credlens-ai .

docker-up:
	docker compose up --build

clean:
	rm -rf .venv .pytest_cache .ruff_cache app/__pycache__ tests/__pycache__ *.egg-info build dist
