.PHONY: run test docker-test bench docker-time local data baseline model stress ui value

SEED ?= 42
ARGS = --out outputs --seed $(SEED)
DATA ?= outputs/seed_$(SEED)/data

PAGE = outputs/seed_42/ui/valuations.html

# Mounts outputs/ so the HTML explorer is kept, then tries to open it.
run:
	docker build --provenance=false -t yubi-challenge .
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" yubi-challenge
	-@python -c "import pathlib, webbrowser; webbrowser.open(pathlib.Path('$(PAGE)').resolve().as_uri())"

docker-test:
	docker build --provenance=false -t yubi-challenge .
	docker run --rm yubi-challenge python -m pytest -q

test:
	python -m pytest -q

bench:
	docker build --provenance=false -t yubi-challenge .
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" yubi-challenge python -m src.cli.benchmark $(ARGS) $(BENCH)

docker-time:
	python -m src.cli.time_docker

local: data baseline model

data:
	python -m src.cli.generate_data $(ARGS)

baseline:
	python -m src.cli.score_baseline $(ARGS)

model:
	python -m src.cli.evaluate_model $(ARGS)

stress:
	python -m src.cli.run_stress $(ARGS)

ui:
	python -m src.cli.build_ui $(ARGS)

value:
	python -m src.cli.value_data --data $(DATA) --out outputs/external $(VALUE)
