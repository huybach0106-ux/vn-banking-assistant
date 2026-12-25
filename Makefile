.PHONY: install data test lint eval-rag api ui up up-gpu clean

install:
	pip install -e ".[dev,serve]"

data:
	python -m data_gen.build_datasets --out data/generated

test:
	pytest -q

lint:
	ruff check .

eval-rag: data
	python -m evaluation.eval_rag --retrievers bm25

api:
	uvicorn bankbot.api:app --reload --port 8080

ui:
	python ui/gradio_app.py

up:
	docker compose up --build api ui

up-gpu:
	docker compose --profile gpu up --build

clean:
	rm -rf data/generated results outputs .pytest_cache .ruff_cache
