# Milcy-algorithm 1-Command Reproduction Makefile (Academic Review 7-4)
#
# Common entrypoints:
#   make test         - Run full pytest suite
#   make verify       - Run paper/doc consistency & audit verification tests
#   make figures      - Generate publication figures from docs/data/
#   make cost         - Measure computational cost & runtime breakdown
#   make sensitivity  - Run parameter/model sensitivity analysis
#   make paper        - End-to-end reproduction: figures + cost + sensitivity + verify

PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest
MPLBACKEND ?= Agg

# Overridable script entrypoints (auto-fallback scans tools/ if renamed)
FIGURES_SCRIPT ?= tools/generate_paper_figures.py
COST_SCRIPT ?= tools/benchmark_compute_cost.py
SENSITIVITY_SCRIPT ?= tools/run_objective_sensitivity.py

BENCH_SEEDS ?= 42,43,44,45,46,47,48,49,50,51
BENCH_ITERS ?= 150
OUTPUT_DIR ?= docs/data

.PHONY: help test verify figures cost sensitivity paper bench paper-bench vlm-grid lint

help:
	@echo "Milcy-algorithm reproduction targets:"
	@echo "  make test         Run full pytest test suite"
	@echo "  make verify       Run paper documentation parity & audit regression tests"
	@echo "  make figures      Generate paper figures (MPLBACKEND=$(MPLBACKEND))"
	@echo "  make cost         Run computational cost benchmark"
	@echo "  make sensitivity  Run sensitivity analysis"
	@echo "  make paper        Run figures, cost, sensitivity, and verify in sequence"
	@echo "  make bench        Run multi-seed paper benchmarks (SEEDS=$(BENCH_SEEDS), ITERS=$(BENCH_ITERS))"
	@echo "  make vlm-grid     Run VLM grid convergence sweep"
	@echo "  make lint         Run agent guard checks, ruff lint, and mypy static checks"

test:
	MPLBACKEND=$(MPLBACKEND) $(PYTEST) -q

verify:
	MPLBACKEND=$(MPLBACKEND) $(PYTEST) -q \
		tests/doc_parity/test_t16_paper_doc_consistency.py \
		tests/doc_parity/test_iss502_cfd_vv_doc_parity.py \
		tests/doc_parity/test_audit_phase5_polish.py \
		tests/cfd/test_iss_505_openfoam_vv_suite.py

figures:
	@script="$(FIGURES_SCRIPT)"; \
	if [ ! -f "$$script" ]; then \
		script=$$(ls tools/*figure*.py 2>/dev/null | head -n 1); \
	fi; \
	if [ -z "$$script" ] || [ ! -f "$$script" ]; then \
		echo "ERROR: figures script not found (expected $(FIGURES_SCRIPT))." >&2; \
		exit 1; \
	fi; \
	echo "Running $$script ..."; \
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) "$$script"

cost:
	@script="$(COST_SCRIPT)"; \
	if [ ! -f "$$script" ]; then \
		script=$$(ls tools/*cost*.py 2>/dev/null | head -n 1); \
	fi; \
	if [ -z "$$script" ] || [ ! -f "$$script" ]; then \
		echo "ERROR: cost benchmark script not found (expected $(COST_SCRIPT))." >&2; \
		exit 1; \
	fi; \
	echo "Running $$script ..."; \
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) "$$script"

sensitivity:
	@script="$(SENSITIVITY_SCRIPT)"; \
	if [ ! -f "$$script" ]; then \
		script=$$(ls tools/*sensitiv*.py 2>/dev/null | head -n 1); \
	fi; \
	if [ -z "$$script" ] || [ ! -f "$$script" ]; then \
		echo "ERROR: sensitivity script not found (expected $(SENSITIVITY_SCRIPT))." >&2; \
		exit 1; \
	fi; \
	echo "Running $$script ..."; \
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) "$$script"

paper: figures cost sensitivity verify

bench:
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) tools/run_paper_benchmarks.py \
		--seeds $(BENCH_SEEDS) \
		--iterations $(BENCH_ITERS) \
		--output-dir $(OUTPUT_DIR)

paper-bench:
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) tools/run_paper_benchmarks.py \
		--seeds 42..61 \
		--eval-budget 1000 \
		--strict-v2 \
		--variants cma_me,full_milcy,cma_es,no_surrogate,no_perturbation,no_mcts,random_search \
		--require-clean-tree \
		--output-dir $(OUTPUT_DIR)

vlm-grid:
	MPLBACKEND=$(MPLBACKEND) $(PYTHON) tools/run_vlm_grid_convergence.py

lint:
	$(PYTHON) .agents/run_checks.py
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy milcy
