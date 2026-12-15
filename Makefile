.PHONY: help install install_precommit
.DEFAULT_GOAL = help

# ANSI Color Codes for pretty terminal output
BLUE   := \033[36m
YELLOW := \033[33m
GREEN  := \033[32m
RED    := \033[31m
RESET  := \033[0m

PKGROOT = src/vardax
TESTS = tests
NOTEBOOKS_DIR = docs/notebooks

help:	## Display this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m\033[0m\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

##@ Installation
.PHONY: install
install: ## Install all project dependencies
	@printf "$(YELLOW)>>> Initiating environment synchronization and dependency installation...$(RESET)\n"
	@uv sync --all-extras
	@uv run pre-commit install
	@printf "$(GREEN)>>> Environment is ready and pre-commit hooks are active.$(RESET)\n"

.PHONY: uv-sync
uv-sync: ## Update lock file and sync dependencies using uv
	@printf "$(YELLOW)>>> Updating and syncing dependencies with uv...$(RESET)\n"
	@uv lock --upgrade
	@uv sync --all-extras
	@printf "$(GREEN)>>> uv environment synchronized.$(RESET)\n"

install_precommit: ## Install precommit tools
	pre-commit install --all-files

##@ Formatting
.PHONY: uv-format
uv-format: ## Run ruff formatter and autofixes over the whole repo (src, tests, docs scripts)
	@printf "$(YELLOW)>>> Formatting code with ruff...$(RESET)\n"
	@uv run ruff format .
	@uv run ruff check --fix .
	@printf "$(GREEN)>>> Codebase formatted successfully.$(RESET)\n"

.PHONY: uv-lint
uv-lint: ## Run the CI Format, Lint and Type Check jobs (ruff on the whole repo, ty on the package)
	@printf "$(YELLOW)>>> Executing static analysis and type checking...$(RESET)\n"
	@uv run ruff format --check .
	@uv run ruff check --no-fix .
	@uv run ty check $(PKGROOT)
	@printf "$(GREEN)>>> Linting checks passed.$(RESET)\n"

.PHONY: uv-typecheck-ci
uv-typecheck-ci: ## Reproduce the CI Type Check env (typecheck group only) — catches CI-only ty issues
	@printf "$(YELLOW)>>> Reproducing CI Type Check env (typecheck group)...$(RESET)\n"
	@rm -rf .venv-typecheck-ci
	@uv venv .venv-typecheck-ci --python 3.13
	@VIRTUAL_ENV=.venv-typecheck-ci uv sync --active --group typecheck
	@VIRTUAL_ENV=.venv-typecheck-ci uv run --active ty check $(PKGROOT)
	@rm -rf .venv-typecheck-ci
	@printf "$(GREEN)>>> CI-env ty check passed.$(RESET)\n"

.PHONY: uv-pre-commit
uv-pre-commit: ## Run all pre-commit hooks
	@printf "$(YELLOW)>>> Running pre-commit hooks on all files...$(RESET)\n"
	@uv run pre-commit run --all-files
	@printf "$(GREEN)>>> Pre-commit checks passed.$(RESET)\n"

##@ Testing
.PHONY: uv-test
uv-test: ## Run the unit tier: unmarked tests, no coverage
	@printf "$(YELLOW)>>> Running the unit tests...$(RESET)\n"
	@uv run --script .github/scripts/ci.py run unit
	@printf "$(GREEN)>>> Passed!$(RESET)\n"

.PHONY: uv-test-docs
uv-test-docs: ## Run the tests that read a README, a page or a notebook
	@printf "$(YELLOW)>>> Running the docs tests...$(RESET)\n"
	@uv run --script .github/scripts/ci.py run docs
	@printf "$(GREEN)>>> Passed!$(RESET)\n"

.PHONY: uv-test-extended
uv-test-extended: ## Run the slow and integration tests (CI runs them after the merge)
	@printf "$(YELLOW)>>> Running the extended tests...$(RESET)\n"
	@uv run --script .github/scripts/ci.py run extended
	@printf "$(GREEN)>>> Passed!$(RESET)\n"

.PHONY: uv-test-all
uv-test-all: ## Run every tier, validation included
	@printf "$(YELLOW)>>> Running every test...$(RESET)\n"
	@uv run --script .github/scripts/ci.py run all
	@printf "$(GREEN)>>> Passed!$(RESET)\n"

.PHONY: uv-test-cov
uv-test-cov: ## Run pytest with coverage report
	@printf "$(YELLOW)>>> Running tests with coverage...$(RESET)\n"
	@uv run pytest $(TESTS) -v --cov=$(PKGROOT) --cov-report=xml:./coverage.xml
	@printf "$(GREEN)>>> Tests with coverage complete.$(RESET)\n"

##@ Notebooks (Jupytext)
.PHONY: nb-to-py
nb-to-py: ## Convert all .ipynb notebooks to .py (percent format)
	@printf "$(YELLOW)>>> Converting notebooks to Python scripts...$(RESET)\n"
	@uv run jupytext --to py:percent $(NOTEBOOKS_DIR)/*.ipynb 2>/dev/null || printf "$(YELLOW)>>> No .ipynb files found.$(RESET)\n"
	@printf "$(GREEN)>>> Conversion complete.$(RESET)\n"

.PHONY: nb-to-ipynb
nb-to-ipynb: ## Convert all .py notebooks to .ipynb
	@printf "$(YELLOW)>>> Converting Python scripts to notebooks...$(RESET)\n"
	@uv run jupytext --to notebook $(NOTEBOOKS_DIR)/*.py
	@printf "$(GREEN)>>> Conversion complete.$(RESET)\n"

.PHONY: nb-sync
nb-sync: ## Sync .py and .ipynb notebooks (update whichever is older)
	@printf "$(YELLOW)>>> Syncing notebooks...$(RESET)\n"
	@uv run jupytext --sync $(NOTEBOOKS_DIR)/*.py
	@printf "$(GREEN)>>> Notebooks synced.$(RESET)\n"

.PHONY: nb-clean
nb-clean: ## Remove all .ipynb files from notebooks directory
	@printf "$(YELLOW)>>> Removing .ipynb files...$(RESET)\n"
	@rm -f $(NOTEBOOKS_DIR)/*.ipynb
	@rm -rf $(NOTEBOOKS_DIR)/.ipynb_checkpoints
	@printf "$(GREEN)>>> Cleanup complete.$(RESET)\n"

##@ Documentation
.PHONY: docs
docs: ## Build the full site (MyST prose + MkDocs API, tutorials executed) into public/
	@printf "$(YELLOW)>>> Building docs...$(RESET)\n"
	@uv run --group docs python scripts/build_docs.py
	@printf "$(GREEN)>>> Docs built in public/$(RESET)\n"

.PHONY: docs-fast
docs-fast: ## Build the full site without executing the tutorials
	@uv run --group docs python scripts/build_docs.py --no-execute

.PHONY: docs-check
docs-check: ## Validate docs sources without rendering the MyST theme
	@uv run --group docs python scripts/build_docs.py --check

.PHONY: docs-api
docs-api: ## Build only the MkDocs API reference into site/
	@uv run --group docs mkdocs build --strict

.PHONY: docs-serve
docs-serve: docs-fast ## Build without executing the tutorials, then serve public/ at http://127.0.0.1:8000
	@uv run python -m http.server 8000 --directory public

.PHONY: docs-deploy
docs-deploy: docs ## Deploy public/ to the gh-pages branch
	@printf "$(YELLOW)>>> Deploying docs to GitHub Pages...$(RESET)\n"
	@uv run --group docs ghp-import --no-jekyll --push --force public
	@printf "$(GREEN)>>> Deployment complete.$(RESET)\n"
