.PHONY: install lint type test eval loadtest check run

install:
	uv pip install -e ".[dev]"

lint:
	ruff check .

type:
	mypy app

test:
	pytest -q

eval:
	python -m evals.run_evals

loadtest:
	python -m scripts.loadtest --concurrency 10 --requests 20

check: lint type test eval

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000
