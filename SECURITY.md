# Security Policy

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities. Report vulnerabilities privately via GitHub Security Advisories or email `support@aldeon.app`.

## Security Design Principles

- **Zero-Cloud Local-First Isolation:** Binds strictly to `127.0.0.1:8020` by default with `StrictOriginMiddleware` and `PrivateNetworkAccessMiddleware` validating allowed origins.
- **Encrypted Local Vault & Privacy Veil:** Credentials and backups use PBKDF2-HMAC-SHA256 (`600,000` iterations) + Fernet encryption (`0600`), and `[PRIVACY_VEILED]` masking strips sensitive balances from RAG and LLM prompts.
- **Read-Only SQL Guardrails:** `/v1/warehouse/query` and NL-to-SQL open DuckDB in `read_only=True` mode and reject mutating statements.
- **Secret Hygiene:** Enforced via `.gitignore` deny-lists and `gitleaks` in CI.
