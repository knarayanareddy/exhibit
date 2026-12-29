# Exhibit: EU AI Act Regulatory Evidence Pack Compiler & Agent Governance Dossier

> **Constitutional Rule**: *Not a conformity assessment. Counsel classifies. Exhibit produces immutable engineering artifacts.*

---

## Overview

European enterprises deploying autonomous AI agents face severe penalties under the EU Artificial Intelligence Act if their systems lack verifiable technical documentation, automated event logging (**Article 12**), demonstrated human oversight (**Article 14**), and proven robustness/cybersecurity (**Article 15**).

**Exhibit** ingests OpenInference and OpenTelemetry agent execution spans (`spans.jsonl`), evaluates traces using deterministic heuristic judges and LLM evaluators, verifies Article 50 AI transparency, captures cryptographic human reviewer sign-offs (`actor=human`), and compiles an immutable `exhibit.json` dossier mapping directly to statutory articles.

---

## Core Regulatory Mapping

- **Article 12 (Automatic Logging)**: Tamper-evident execution traces, SHA-256 digests of all inputs and outputs, execution durations, and model identification.
- **Article 14 (Human Oversight)**: Named reviewer credentials (e.g. Dr. Aris Thorne), timestamped intervention records, and signed audit receipts. Anonymous or automated compliance rubber-stamping is prohibited.
- **Article 15 (Accuracy, Robustness & Cybersecurity)**: Prompt injection immunity benchmarks (`ex-inject-01`), JSON schema conformance rates, and an explicit `limitations` declaration.
- **Article 50 (Transparency & AI Disclosure)**: Verification that the agent explicitly declared itself as an artificial intelligence system.

---

## Architecture

```mermaid
graph TD
    A["Agent Execution Spans (spans.jsonl)"] --> B["Phase 1: Ingestion & OpenInference Trace Parsing"]
    B --> C["Phase 2: Trace Evaluation & Injection Immunity Engine"]
    C --> D["Phase 3: Governance Policy & Human Oversight (actor=human)"]
    D --> E["Phase 4: Dossier Compiler -> exhibit.json & Compliance Console"]
```

---

## Quickstart

```bash
# Install dependencies
pip install -e .

# Run test suite
pytest

# Launch the compliance operator console
python -m exhibit.main serve --port 8000
```

## Verification

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e '.[dev]'
ruff check exhibit tests --select E9,F63,F7,F82
pytest -q
```

The test suite checks the FastAPI health/dashboard headers, benign and
prompt-injection fixture ingestion, export fail-closed behaviour without a
verified human review, signed receipt-chain storage, and evaluator binding to
the canonical trace digest.

## Security and operational notes

- The server binds to `127.0.0.1` by default (`EXHIBIT_HOST` / `--host` can
  change this; do not expose it to untrusted networks without an authenticating
  reverse proxy).
- Human-review export is disabled until `EXHIBIT_REVIEW_PUBLIC_KEY` (or
  `EXHIBIT_REVIEW_PUBLIC_KEY_BASE64`) is configured. The review endpoint
  verifies the signed `actor=human` record and fails closed on missing keys,
  invalid signatures, or mismatched job evidence.
- Audit receipts are stored in SQLite with a hash chain and HMAC signature.
  Set `EXHIBIT_AUDIT_SIGNING_KEY` (or `EXHIBIT_AUDIT_KEY_PATH`) in production;
  without a key the process generates an ephemeral key, so receipts cannot be
  verified across restarts.
- Optional remote LLM judging is off by default (`EXHIBIT_ENABLE_LLM=false`);
  enabling it requires `EXHIBIT_OPENROUTER_API_KEY`. Deterministic offline
  heuristics are used otherwise and when the remote call fails.
- Uploads are capped by `EXHIBIT_MAX_UPLOAD_BYTES`, compressed bodies are
  rejected, HTML responses include a nonce-based CSP, and API responses set
  `no-store` and security headers. This is a local engineering-evidence tool,
  not a complete multi-tenant deployment or a legal conformity assessment.
- The dashboard template (`web/templates/dashboard.html`) is intentionally
  minimal and server-rendered; browser rendering was not visually tested.

## Current status and limitations

- The tracker/API ingest, deterministic evaluation, fail-closed export gate,
  and receipt-chain store are implemented and covered by the tests above.
  The full human-review signing flow requires a configured reviewer key and is
  not exercised by the default test suite.
- Live OpenRouter/Ollama evaluation, browser UI interaction, and deployment
  hardening were not exercised in this environment.
