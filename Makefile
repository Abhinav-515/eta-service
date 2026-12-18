install:
	pip install -r requirements-dev.txt
lint:
	ruff check src tests
test:
	pytest -q
train:
	PYTHONPATH=src python -m eta_service.training.train --config configs/train.yaml
serve:
	PYTHONPATH=src uvicorn eta_service.serving.app:app --reload
