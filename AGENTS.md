# Copilot Agent Guidelines for vardax

This document defines the workflow rules that every Copilot coding-agent session
**must** follow when contributing to this repository.

---

## 1. Quality gates — run before every commit

Before calling `report_progress` (which commits and pushes), always verify that
all four quality gates pass locally.  Fix any failures before committing.

```bash
# Formatting — the whole repo, as the CI Format job does (tests included)
ruff format .

# Linting — the whole repo, as the CI Lint job does (tests included)
ruff check --no-fix .

# Type checking — the package only, as the CI Type Check job does
ty check src/vardax/

# Tests — the unit tier and the tests that read the docs (see "Test tiers")
uv run poe test
uv run poe test-docs
```

Ruff runs on `.` rather than `src/vardax/` because CI does: a lint error in
`tests/` fails the PR just like one in the package. `--no-fix` makes the
local check strict; `pyproject.toml` sets `fix = true`, so a plain
`ruff check` would silently rewrite files instead of reporting them.

Alternatively, use the `poe` tasks:

```bash
uv run poe format   # ruff format . + ruff check --fix .
uv run poe lint     # ruff format --check . + ruff check --no-fix . + ty check src/vardax
uv run poe test     # the unit tier
uv run poe test-docs      # the tests that read a README, a page or a notebook
uv run poe test-extended  # the slow and integration tests (CI runs them after the merge)
uv run poe test-all       # every tier
```

All four must be **clean (exit 0)** before any commit is pushed.

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together. A module marks itself with a module-level `pytestmark`.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label (add it when a solver, a cycle or an amortized model changes) | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python, and on macOS |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`, a ratchet that is never lowered to make a PR pass. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

---

## 2. Conventional Commits

Every **PR title** and every **commit message** must follow the
[Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>(<optional scope>): <subject>
```

- `type` must be one of: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`,
  `test`, `build`, `ci`, `chore`, `revert`
- `subject` must start with a **lowercase letter**
- No period at the end of the subject

**Valid examples:**

```
feat: add simulate_lorenz96 to dynamical_systems
fix: correct unused-variable lint error in priors
docs: add AGENTS.md with workflow guidelines
test: add tests for L96Prior forward pass
chore: auto-format dynamical_systems.py with ruff
```

**Invalid examples (do not use):**

```
Add Lorenz-96 support                  # missing type prefix
Feat: Add new feature                  # type must be lowercase; subject capitalised
feat: Add new feature.                 # subject must start lowercase; trailing period
```

---

## 3. PR title and description stability

- The **PR title** must be set once (using conventional-commit format) and
  **never changed** in subsequent sessions.
- The **PR description** is a living document.  Each session may only
  **append** new information (e.g. a new checklist section or bullet points).
  Do **not** rewrite or delete existing content.
- Use `report_progress` to incrementally update the description checklist;
  keep the overall structure consistent across updates.
