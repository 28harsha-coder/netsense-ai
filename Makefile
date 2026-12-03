.PHONY: install install-dl train test lint run docker

export PYTHONPATH := src

install:
	pip install -r requirements.txt

install-dl:
	pip install -r requirements-dl.txt

train:
	python -m netsense.train

test:
	pytest

lint:
	ruff check src tests

run:
	uvicorn netsense.api:app --reload --port 8000

docker:
	docker compose up --build
