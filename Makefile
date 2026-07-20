.PHONY: install test validate core pinn full final clean

install:
	python -m pip install --upgrade pip
	pip install -e .
	pip install -r requirements-dev.txt

test:
	pytest -q

validate:
	python scripts/validate_repository.py

core:
	python scripts/run_pipeline.py --profile core

pinn:
	python scripts/run_pipeline.py --profile pinn

full:
	python scripts/run_pipeline.py --profile full

final:
	python scripts/run_stage4_6.py

clean:
	python scripts/clean_generated_outputs.py --dry-run
