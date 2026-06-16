.PHONY: help setup data pipeline api dashboard test lint clean

help:
	@echo "setup      install python dependencies"
	@echo "data       download real Olist data + build features"
	@echo "pipeline   run the full analytics + ML pipeline"
	@echo "api        serve the FastAPI model API on :8000"
	@echo "dashboard  launch the Streamlit dashboard"
	@echo "test       run the test suite"
	@echo "lint       ruff lint"

setup:
	pip install -r requirements.txt

data:
	python -m src.data.download
	python -m src.data.build_features

pipeline:
	python scripts/run_pipeline.py

api:
	uvicorn src.api.main:app --reload --port 8000

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check src tests

clean:
	rm -rf data/processed/* models/*.joblib models/*.pkl reports/figures/*.png mlruns
