.PHONY: reproduce-small test

reproduce-small:
	uv sync --extra dev
	uv run strategic-bench smoke
	uv run strategic-bench run --config configs/smoke.yaml --output artifacts/local/reproduce-small

test:
	uv run ruff check .
	uv run pytest --cov=strategic_bench --cov-report=term-missing
