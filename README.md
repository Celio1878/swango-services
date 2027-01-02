# SwanGo Services (v2.0.0 — Zero-Cloud, Local-First Desktop Orchestrator)

100% free, Apache-2.0 open-source, login-free, zero-cloud desktop orchestrator for **SwanGo** (`http://127.0.0.1:8020`).

## Stack
- **API:** Python >=3.12,<3.14 (CI Python 3.13) + FastAPI (`<0.135.0`) + SQLModel (SQLite WAL `0o600`) + `PrivateNetworkAccessMiddleware` + `StrictOriginMiddleware` (`53` OpenAPI paths / `57` ops, `43` pytest [`42` CPU + `1` GPU])
- **Market Warehouse & Reloads:** Embedded **DuckDB** + `dbt-duckdb` (`9` Bronze / `6` Silver / `5` Gold = **`49` dbt build nodes**: `11` SQL models + `36` data tests + `2` unit tests, publish-gated sync to local SQLite WAL, `APScheduler` nightly ETL, two-tier `/v1/markets/reload/quick` & `/etl/stream` SSE reload, and `read_only=True` `/warehouse/query` + `/ai/nl-to-sql`)
- **Local Machine Learning Workbench (`/v1/ml/*`):** `numpy` + `scikit-learn` Walk-Forward Ridge / GradientBoosting Forecasting + EWMA Volatility Cones (chronological split before scaling), K-Means + Silhouette + 2D PCA Regime Clustering, Isolation Forest Market/Cashflow Anomaly Detection, and RandomForest Permutation Feature Importance
- **Local AI (Text, Documents & Graphs — Zero Speech/TTS):**
  - Host Ollama two-lane (`llama3.1:latest` fast + `qwen3.5:9b` deep + `qwen3.5-fast:9b` CLIP vision, `trust_env=False`, `think: false`, `num_ctx=4096`) + model switcher (`model_override`)
  - Grounded RAG Copilot Chat (`/v1/ai/copilot`), Chart Explanation (`/v1/ai/explain-chart`), Per-Section Multi-Pass Research Dossiers + **Numeric Grounding & CVM Res. 20 Compliance Critic**
  - **NL-to-Deterministic Simulation & Graph Copilot** (strict JSON -> Can-I-Buy, Stress Test, 1,000-path Monte Carlo, DARF)
  - **Multi-Document Local Financial RAG** (BM25 + 3-gram + optional Ollama `/api/embed`, `[PRIVACY_VEILED]`-safe)
  - **Hybrid Document Ingestion** (deterministic `pypdf`/XLSX/OFX/CSV first -> local CLIP Vision OCR fallback for scanned SINACOR notes & receipts)
- **Tax-Aware Rebalancing (`/v1/finances/rebalance`):** Pure-function `Contribution-Only` (`R$ 0` DARF) and `Full Rebalance` planner respecting Brazil's `R$ 20,000/mo` stock DARF exemption and non-exempt FII (20%) / ETF & BDR (15%) rules.
- **Integrated Receita Federal CBS Sync (`/v1/tax-reform/*`):** Local OS Keyring/Fernet OAuth 2.0 vault + 55-min cached token + automated 4-step async `apuracao-cbs` v2 flow (`debitos`, `creditos`, `pagamentos`, `recolhimentos`, `pcont`, `rad`) + loopback-only local RTC Calculator health probe.
- **Verifiable Sharing & Backups:** Stateless `#v1=` URL-fragment SHA-256 packages + cross-compatible **PBKDF2-HMAC-SHA256 (`600_000` iters) + AES-256-GCM** encrypted backups (with legacy Fernet decrypt compatibility).

## Quickstart
```bash
uv sync --extra dev
uv run swango doctor
uv run swango serve
```
