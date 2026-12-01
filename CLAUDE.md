# CLAUDE.md — Piano RAG Engineering & Verification Workflow

This file defines mandatory architecture contracts, data quality checks, and verification protocols for AI coding agents (Claude Code, Cursor, Gemini CLI) working in this repository.

## 1. Project Context & Environment

- **Platform:** Databricks Serverless / Unity Catalog (`<catalog>.<schema>`), Delta Lake (CDF enabled), Mosaic AI Vector Search, MLflow.
- **Core Pipeline:** `lesson_metadata` + Argon-corrected transcripts -> `silver_lesson_chunks` (Delta + CDF + PK) -> Delta Sync Vector Indexes (`qwen3-embedding-0-6b` vs `gte-large-en`) -> Dual-Track RAG Evaluation (`eval/reports/`).
- **Documentation Language:** English. Preserve Traditional Chinese where it appears in domain source content or prompts.

## 2. Spec-First Workflow

Before writing or modifying pipeline/evaluation code:

1. State the exact **input/output schema** (column names, types, nullable constraints, primary keys).
2. Identify **edge cases** (empty fields, duplicate rows, layout variants, unanswerable queries).
3. Define **deterministic verification assertions** that prove the change is correct.
   Do not jump directly into implementation without confirming these three items.

## 3. Non-Negotiable Data Engineering Rules

- **Runtime Hygiene (Databricks):** NEVER `%pip install google-generativeai` or deprecated SDKs that downgrade `protobuf` (Spark Connect requires `protobuf >= 6.33.x`). Prefer zero-install native `requests` + PySpark + built-in `mlflow`.
- **Deterministic Keys & Idempotency:**
  - Always join lessons on integer `lesson_no`, NEVER on raw date strings (filename dates can diverge from schedule metadata, e.g., Lesson 84). Flag discrepancies explicitly via `filename_date_mismatch`.
  - Generate deterministic primary keys (`L{lesson_no:03d}_{chunk_type}_{seq:03d}`) so reruns overwrite cleanly without duplicate accumulation.
  - Before creating a Delta Sync Vector Search Index, ensure `delta.enableChangeDataFeed = true`, `chunk_id SET NOT NULL`, and an explicit Unity Catalog `PRIMARY KEY (chunk_id)` constraint.
- **Zero-Trust on Numeric & Join Outputs:**
  - After every join or deduplication, log and verify row counts before and after (guard against fan-out inflation).
  - Never silently drop rows or coerce unexpected nulls without logging a DQ flag or summary count.
  - Omit completely empty metadata columns from Silver schemas rather than polluting downstream tables with 100% NULL fields.

## 4. LLM & Structured Output Guardrails

- **Controlled Vocabulary (Retrieve-then-Judge):**
  - Never allow an LLM to invent entity names, piece titles, or IDs freely. Pass only the bounded candidate list for that lesson (plus `"general_or_technique"`).
  - Enforce a hard Python assertion after LLM calls: `matched_piece` MUST be 100% within the allowed set; any out-of-vocab output must fall back safely and set `needs_review = True`.
- **Reasoning Model Compatibility:**
  - Always normalize `choices[0]["message"]["content"]` to handle both plain strings and structured `list` blocks (`type: "reasoning"` vs `type: "text"`), and strip `<think>...</think>` blocks before JSON parsing.
  - Allocate generous `max_tokens` (>= 2048 for judges, >= 12000 for batch generation) because reasoning tokens count against the output budget.
- **Batch JSON Stability:**
  - Prefer line-delimited JSONL (one object per line) over monolithic JSON arrays so a single malformed item never fails the entire batch.
  - Instruct Traditional Chinese prompts to use full-width quotes `「」` inside values instead of unescaped ASCII `"`.

## 5. Evaluation Integrity Rules (Learned from V1 -> V2 Audit)

- **Deterministic First:** Anything verifiable by code (Recall@k, section format compliance, citation existence against `retrieved_chunk_ids`, timestamp monotonicity, Chinese char-level repetition anomaly) MUST be computed deterministically—never delegated to an LLM judge.
- **Metric Decoupling:** Keep `citation_accuracy` independent of `abstention_accuracy`. A valid citation pointing to a real retrieved chunk must never be scored `0.0` solely because an abstention keyword missed.
- **Blind Groundedness Judging:** When scoring `groundedness` (faithfulness to retrieved context), DO NOT pass `answerability` or `expected_facts` to the judge prompt—this prevents label anchoring bias from corrupting factual verification.
- **Cross-Family Judging:** Avoid using the same model family as both generator and judge to reduce self-preference bias.
- **Negative Verification for Unanswerable Tests:** Before marking any Golden Dataset query as `unanswerable`, programmatically scan **100% of Silver chunks** (not a sample) to verify zero keyword hits.
- **Honest Experiment Logging:** Always report the actual executed `gen_model` logged in MLflow/CSV—never rely on a hardcoded run name if endpoint auto-selection fell back to a different model.

## 6. Security & Privacy Boundaries

NEVER commit, print, or include in markdown/screenshots:

- Raw audio files (`*.m4a`), full private lesson transcripts (`*_雅婷.txt`, `*_corrected.txt`), or binary `.parquet` dumps.
- API keys, service account JSON filenames/hashes, personal or company email addresses, or private Databricks Workspace URLs.
  Run a secret/PII grep scan before every `git push`.

## 7. Definition of Done (Verification Checklist)

Before declaring any code change complete, verify and report:

- [ ] Row count & Primary Key uniqueness assertions pass (`100%`).
- [ ] Controlled vocabulary & schema assertions pass (`100%`).
- [ ] Spot-check at least 2 edge cases (e.g., dual layout Lesson 83 vs 87; flagged `needs_review` rows; unanswerable queries).
- [ ] Any metric anomaly (e.g., sudden 0.00 score or latency spike) is inspected at row-level JSONL detail before drawing conclusions.
