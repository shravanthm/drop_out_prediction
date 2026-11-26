.PHONY: help install train app test lint format anonymize clean

help:
	@echo "Available commands:"
	@echo "  make install    - Install required dependencies"
	@echo "  make train      - Train model and generate models/student_risk_model.pkl & metadata.json"
	@echo "  make app        - Launch Streamlit application"
	@echo "  make test       - Run test suite with pytest"
	@echo "  make lint       - Run ruff linter checks"
	@echo "  make format     - Format codebase with ruff"
	@echo "  make anonymize  - Run data anonymization script on CSVs"
	@echo "  make clean      - Remove build and test caches"

install:
	pip install -r requirements.txt

train:
	python scripts/train.py --data data/training.csv --threshold 0.40

app:
	streamlit run app.py

test:
	python -m pytest -v

lint:
	ruff check .

format:
	ruff format .

anonymize:
	python scripts/anonymize.py

clean:
	rm -rf .pytest_cache/ .ruff_cache/ __pycache__/ src/__pycache__/ tests/__pycache__/
