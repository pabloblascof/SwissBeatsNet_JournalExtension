# SwissBeatsNet journal extension.
# Conda env name is `ecg` (see environment.yml).

.PHONY: help setup test lint repro-anchor registry-check paper clean

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: ## Create the conda environment from environment.yml
	conda env create -f environment.yml || conda env update -f environment.yml

test: ## Run unit tests, including the compass battery
	python -m pytest tests/ -v

lint: ## Check the hard rules that can be checked mechanically
	@echo "-- rule 1: no metric literals typed into the paper"
	@test -f paper/main.tex || (echo "   FAIL: paper/main.tex missing; this check would pass vacuously" && exit 1)
	@test -f paper/supplement.tex || (echo "   FAIL: paper/supplement.tex missing; this check would pass vacuously" && exit 1)
	@if grep -nE '[^0-9]0\.[0-9]{3}' paper/main.tex paper/supplement.tex | grep -qvE '%[[:space:]]*CONST'; then \
	  echo "   FAIL: numeric literal in main.tex or supplement.tex; generate it from the registry"; \
	  grep -nE '[^0-9]0\.[0-9]{3}' paper/main.tex paper/supplement.tex | grep -vE '%[[:space:]]*CONST'; exit 1; fi
	@echo "-- rule 1: no metric literal typed into paper/main.tex, paper/sections/*.tex or the supplement"
	@python -m scripts.paper.lint_numbers --quiet paper/main.tex paper/sections/*.tex paper/supplement.tex \
	  $$(ls paper/supplement/*.tex paper/report.tex paper/report/*.tex 2>/dev/null)
	@echo "-- rule 7: metrics come from src/eval/metrics.py and nowhere else"
	@test -f src/eval/metrics.py || (echo "   FAIL: src/eval/metrics.py missing" && exit 1)
	@if grep -rnE "roc_auc_score|average_precision_score" --include='*.py' src/ --exclude-dir=eval; then \
	  echo "   FAIL: metric computed outside src/eval/"; exit 1; fi
	@echo "-- S0.3: nothing under src/ may import the patched helper (its compute_auc returns 0)"
	@if grep -rnE '^[[:space:]]*(from|import)[[:space:]]+helper_code_patched' \
	     --include='*.py' src/ scripts/; then \
	  echo "   FAIL: src/ or scripts/ imports helper_code_patched; AUROC would be a fabricated zero"; exit 1; fi
	@echo "OK"

repro-anchor: ## S0.1 - retrain CinC submission 2813 as the anchor
	@echo "S0.1 not yet implemented - see docs/journal/PLAN.md"
	@exit 1

registry-check: ## Validate results/registry.jsonl against the schema
	python -m scripts.validate_registry

paper: ## Regenerate all tables and figures from the registry, then build
	python -m scripts.paper.build
	cd paper && latexmk -pdf main.tex

clean: ## Remove build products and caches
	find . -path ./.venv -prune -o -name '__pycache__' -type d -print0 | xargs -0 rm -rf
	cd paper && latexmk -C 2>/dev/null || true
