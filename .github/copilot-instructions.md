# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the single source of truth for every coding agent working here. Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- vardax is variational data assimilation in JAX, in `src/vardax/_src/`, re-exported at the top level: seven analysis methods as `equinox` modules that minimise one cost.
- Before the pull request, from the repo root: `uv run poe test`, `uv run poe test-docs`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run poe typecheck`. Lint the whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the test that reproduces it. Don't nitpick what ruff and the formatter handle.
- Never push or merge to `main` unless told to; never replace an existing PR description, only append to it.
- Path-scoped standards live in `.github/instructions/`.
