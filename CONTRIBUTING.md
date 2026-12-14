# Contributing to SwanGo Services

1. **Branching:** Branch from `develop`. Never push directly to `main`.
2. **Conventional Commits:** Prefix commits with `feat(swango-services):`, `fix(swango-services):`, `chore(swango-services):`, etc.
3. **Security Gate:** Never commit `.env`, API keys, `.duckdb` or `.db` files, or personal financial statements. Run `gitleaks detect --redact` before pushing.
4. **Quality Gates:** Ensure `ruff check src tests`, `mypy src`, `pytest -m "not gpu"`, `dbt parse --target ci`, and `terraform validate` pass before opening a PR.
5. **License:** Contributions are licensed under the Apache License, Version 2.0.
