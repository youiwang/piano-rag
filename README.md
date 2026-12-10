# Piano RAG — A Verifiable Personal Piano Learning Knowledge Base

This project transforms 10 personal piano lessons (Lessons 78–87) into a Databricks Medallion RAG system with data lineage, controlled piece labeling, and an automated evaluation loop.

The project is not primarily about building a chat interface. It addresses three practical data and AI engineering problems:

1. **Unstructured data quality:** compare multiple speech-to-text (STT) sources, detect Chinese-character hallucination, support dual transcript layouts, and prevent cross-table date conflicts.
2. **Controlled LLM labeling and human-in-the-loop review (HITL):** use Retrieve-then-Judge with a controlled vocabulary to prevent piece-name hallucinations and flag transcript-versus-schedule contradictions.
3. **Quantifiable dual-track evaluation and root-cause analysis:** combine deterministic code checks with cross-family LLM-as-a-Judge, record experiments in MLflow, and implement a complete anomaly → exam and judge audit → correction and rerun loop (V1 → V2).

---

## System Architecture (Medallion + Evaluation Loop)

```mermaid
flowchart TD
    %% Styling
    classDef userQuery fill:#f0f4f8,stroke:#4a90e2,stroke-width:2px,color:#333
    classDef dataPrep fill:#f9f0ff,stroke:#9b59b6,stroke-width:2px,color:#333
    classDef retrieval fill:#e8f5e9,stroke:#2ecc71,stroke-width:2px,color:#333
    classDef generation fill:#fff3e0,stroke:#f39c12,stroke-width:2px,color:#333
    classDef evaluation fill:#ffebee,stroke:#e74c3c,stroke-width:2px,color:#333
    classDef index fill:#e3f2fd,stroke:#3498db,stroke-width:2px,color:#333

    %% 1. Data Preparation & Indexing (Offline)
    subgraph DataPrep [Data Preparation & Indexing]
        direction TB
        A1["Raw Audio & Transcripts<br/><i>Bronze</i>"]:::dataPrep --> A2["Lesson Metadata<br/><i>Dimension</i>"]:::dataPrep
        A2 --> A3["Semantic Chunking &<br/>Controlled Labeling<br/><i>Silver</i>"]:::dataPrep
        A3 --> A4["Context-Prefix Assembly"]:::dataPrep
        A4 --> A5[("Vector Search Index<br/><i>qwen3-embedding</i>")]:::index
    end

    %% 2. User Query
    U["User Query"]:::userQuery --> R1

    %% 3. Retrieval (Online)
    subgraph Retrieval [Retrieval Phase]
        direction TB
        R1["Hybrid Search<br/><i>Dense + Keyword</i>"]:::retrieval
        R1 -.-> A5
        A5 -.-> R2["Top-K Chunks"]:::retrieval
    end

    %% 4. Generation (Online)
    subgraph Generation [Generation Phase]
        direction TB
        R2 --> G1["Prompt Assembly"]:::generation
        G1 --> G2["Frozen LLM<br/><i>Llama 4 Maverick</i>"]:::generation
        G2 --> G3["Output Answer"]:::generation
    end

    %% 5. Evaluation Loop (Offline/Batch)
    subgraph Evaluation [Evaluation & Audit Loop]
        direction TB
        G3 -.-> E1["Deterministic Checks<br/><i>Citation, Format</i>"]:::evaluation
        G3 -.-> E2["LLM-as-a-Judge<br/><i>Blind Groundedness</i>"]:::evaluation
        E1 --> E3["MLflow Metrics"]:::evaluation
        E2 --> E3
    end

    %% Connections between subgraphs
    DataPrep ~~~ Retrieval
    Retrieval --> Generation
```

> This diagram is a high-level architecture summary. For the complete Databricks notebook flow and V1-to-V2 evaluation loop, see [flowchart.md](flowchart.md). Where the diagram differs from the notebooks or actual run results, the notebooks and MLflow records are authoritative.

| Data tier          | Databricks asset                                                       | Role and key specification                                                                                                                                                         |
| ------------------ | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Bronze**         | `raw_audio/*.m4a`<br>`audio_transcripts` (Delta)                       | Preserves source recordings and Whisper/STT baselines for data lineage and anomaly cross-checking                                                                                  |
| **Dimension**      | `lesson_metadata` (Delta)                                              | Deduplicated and cleaned lesson-piece dimension table. Uses integer `lesson_no` as the join key and creates the composite `piece_label` from `book_source - piece_name`            |
| **Silver**         | `silver_lesson_chunks` (Delta)<br>**185 rows / CDF + PK**              | Trusted source for timestamp chunking, controlled labeling, context-prefix assembly, and DQ assertion validation. Change Data Feed supports incremental downstream synchronization |
| **Gold**           | `silver_chunks_idx_qwen3`<br>`silver_chunks_idx_gte`                   | Mosaic AI Vector Search Delta Sync indexes (`Triggered`) for RAG retrieval and multilingual model comparison                                                                       |
| **Golden Dataset** | `data/golden/golden_rag_v1.jsonl`<br>`data/golden/golden_rag_v2.jsonl` | Ground-truth test sets outside the pipeline (five question types, including unanswerable questions) for regression testing every revision                                          |

---

## Core Data Quality Design

Before writing to `silver_lesson_chunks`, the pipeline enforces these validation and safeguard gates:

- **Dual-layout parsing:** supports separate `###` piece headings, as in Lesson 83, and timestamp-inline headings, as in Lesson 87. The parser also separates the trailing `summary` block.
- **Integer keys instead of date joins:** Lesson 84 exposed a mismatch between the filename date (`20260915`) and schedule date (`2026/9/26`). Records now join on integer `lesson_no` and transparently set `filename_date_mismatch`.
- **Controlled-vocabulary labeling:** sends the full lesson timeline as context so the model preserves continuity, but restricts `matched_piece` to that lesson's CSV candidates plus `"general_or_technique"`. Label coverage reached **100%**; music-history or warm-up passages are not forced into a piece label.
- **Automatic anomaly capture (`needs_review`):** when a transcript names a piece that conflicts with the schedule, the pipeline sets `needs_review = true` and records the reason. For example, Lesson 87 at `00:59:10` mentions the fifth étude, but the schedule lists only Czerny Nos. 1 and 6.
- **Pre-write assertions:** verify unique `chunk_id` keys, strictly increasing timestamps within each lesson, and repeated Chinese-character hallucinations without relying on whitespace tokenization.

---

## Experiments and Quantitative Evaluation

### Phase 1: STT Selection and Gemini Batch-Correction Comparison (Flash vs. Argon)

1. **STT baseline:** GCP Speech-to-Text missed roughly 60% of the dialogue in Lesson 78 and repeatedly mistranscribed domain terms, so it was rejected. Whisper required 15-minute chunks at 32 kbps and could not receive instructions through `prompt` because repetition hallucinations followed. The selected approach uses Yating transcripts with a piano-domain dictionary and Gemini batch correction.
2. **Gemini correction-model decision:** a blind comparison by cross-family judge `gpt-oss-120b` checked whether `gemini-4-argon` retained more detail or merely produced more text than `gemini-3.8-flash` (5,084 versus 2,898 characters) across all 10 lessons:

| Metric (10-lesson average)      | `gemini-3.8-flash` (Vertex) | **`gemini-4-argon` (Vertex, selected)** |
| ------------------------------- | --------------------------: | --------------------------------------: |
| Per-lesson latency              |        32.8s _(n=7 Vertex)_ |               **85.2s _(n=10 Vertex)_** |
| Characters / timestamps         |                2,898 / 12.4 |                        **5,084 / 17.9** |
| Cross-family judge score (1–5)  |                        4.35 |                                **4.75** |
| 10-lesson head-to-head win rate |                30% (3 wins) |                        **70% (7 wins)** |

> See [`eval/reports/flash_vs_argon_judge_report.md`](eval/reports/flash_vs_argon_judge_report.md) for per-lesson scores and rationale.

---

### Phase 2 (V1): 2×2 Retrieval-Control Experiment (Embedding × Query Mode)

To measure the gap for an English-oriented managed model on Traditional Chinese music terminology and validate hybrid search, two Delta Sync indexes were built over the same 185 Silver chunks. The 2×2 experiment used deterministic code metrics plus a cross-family `gpt-oss-120b` judge:

| Metric (`piano_rag_eval_v1`) | B1 `gte + ANN` | B2 `gte + HYBRID` | B3 `qwen3 + ANN` | B4 `qwen3 + HYBRID` |
| ---------------------------- | -------------: | ----------------: | ---------------: | ------------------: |
| **Recall@5 (Chunk)**         |           0.27 |              0.53 |             0.61 |            **0.66** |
| **Recall@5 (Lesson)**        |           0.49 |          **0.79** |             0.71 |                0.76 |
| **Correctness**              |           0.54 |              0.61 |         **0.69** |                0.63 |
| **Groundedness**             |           0.85 |              0.69 |         **0.89** |                0.82 |
| **Citation Accuracy**        |           0.88 |          **1.00** |             0.94 |                0.94 |
| **Relevance**                |           0.94 |          **0.96** |         **0.96** |                0.95 |
| **Format Compliance**        |           1.00 |              1.00 |             1.00 |                1.00 |
| **Abstention Accuracy**      |           1.00 |              1.00 |             1.00 |         **0.00 ⚠️** |
| **p50 / p95 Latency (s)**    |    3.62 / 6.55 |       3.92 / 6.25 |  **3.24 / 5.05** |         3.69 / 7.60 |

**V1 finding:** with ANN retrieval only, the English-oriented `gte-large-en` model achieved only **0.27** chunk recall. Switching to multilingual `qwen3-embedding-0-6b` increased recall to **0.61** (+34 percentage points), identifying multilingual embeddings as the key bottleneck for Traditional Chinese RAG.

---

### V1-to-V2 Anomaly Audit: Why Did the Strongest Retriever Produce a Zero Abstention Score?

V1 exposed a counterintuitive result: `B4_qwen3_HYBRID` achieved the highest chunk recall (0.66), but `abstention_accuracy` was **0.00** and groundedness trailed B3. Inspecting `piano_016` in [`eval/reports/eval_details_B4_qwen3_HYBRID.jsonl`](eval/reports/eval_details_B4_qwen3_HYBRID.jsonl) revealed four linked causes:

1. **Golden Dataset sampling blind spot (false unanswerable):** the V1 draft sampled 30 of 185 chunks and incorrectly labeled “Which lesson discusses Bach's _Well-Tempered Clavier_ in detail?” as unanswerable. Lesson 87 actually contains a music-history passage (`L087_transcript_002`, `00:02:00–00:03:41`) discussing the work and the Picardy third.
2. **Accurate retrieval penalized as failure:** B4 retrieved `L087_transcript_002` accurately and answered that Lesson 87 mentioned the work but had no detailed available practice record. It was marked wrong because it did not match a fixed abstention keyword; B1–B3 failed to retrieve the evidence and happened to receive the abstention score.
3. **Coupled metric bug:** V1 linked `citation_accuracy` for unanswerable questions to `abstained`, so B4's valid citation to `L087_transcript_002` was incorrectly scored zero.
4. **LLM judge label-anchoring bias:** supplying the incorrect `answerability = "unanswerable"` to the judge prompt caused the judge to assign `Groundedness = 2/5` despite seeing the transcript evidence.

**V2 engineering fixes:**

- **Negative verification:** scan all 185 chunks and ensure every unanswerable question in `golden_rag_v2.jsonl` has **zero keyword matches** across the full corpus.
- **Metric decoupling:** calculate `citation_accuracy` independently by checking whether the cited `chunk_id` exists in that run's `retrieved_chunks`.
- **Blind groundedness judge:** make this a separate call that hides `answerability` and `expected_facts` while evaluating faithfulness.

---

### Phase 2 (V2): Verification and Generation-Model Tradeoff (General-Fast vs. Heavy Reasoning)

After correcting the test set and evaluator, `piano_rag_eval_v2` was rerun. The experiment also compared `Llama 4 Maverick` with the `GPT OSS 120B` reasoning model:

| Metric (`piano_rag_eval_v2`)  | `V2_B3` (`qwen3 + ANN`)<br>Gen: `Llama 4 Maverick` | **`V2_B4` (`qwen3 + HYBRID`, overall winner)**<br>Gen: `Llama 4 Maverick` | `V2_B4` (`qwen3 + HYBRID`)<br>Gen: `GPT OSS 120B`\* |
| ----------------------------- | -------------------------------------------------: | ------------------------------------------------------------------------: | --------------------------------------------------: |
| **Recall@5 (Chunk / Lesson)** |                                        0.61 / 0.71 |                                                           **0.66 / 0.76** |                                     **0.66 / 0.76** |
| **Abstention Accuracy**       |                                           **1.00** |                                                     **1.00** _(V1: 0.00)_ |                                            **1.00** |
| **Citation Accuracy**         |                                               0.94 |                                                     **1.00** _(V1: 0.94)_ |                                                0.88 |
| **Groundedness (blind)**      |                                               0.81 |                                                                  **0.86** |                                                0.79 |
| **Correctness**               |                                           **0.71** |                                                                      0.68 |                                                0.70 |
| **Relevance**                 |                                           **0.88** |                                                                      0.82 |                                                0.81 |
| **Format Compliance**         |                                               1.00 |                                                                      1.00 |                                                1.00 |
| **p50 / p95 Latency (s)**     |                                        3.96 / 6.90 |                                                           **3.60 / 6.83** |                                    5.66 / **18.68** |

_\* Note: the original CSV run name was `V2_B4_fast_gpt20b`; endpoint auto-routing fell back to `databricks-gpt-oss-120b`, which is recorded in the `gen_model` field._

**V2 technical decision:**

1. After removing test-set and judge contamination, **`qwen3 + HYBRID` with `Llama 4 Maverick`** wins overall on abstention, citation validity (`1.00`), blind groundedness (`0.86`), and p50 latency (`3.60s`).
2. **The heavy reasoning model is not the best RAG generator:** on the same retrieved context it improves correctness by only `+0.02`, while p95 latency rises 2.7× (`6.83s` to `18.68s`) and groundedness drops from `0.86` to `0.79` and citation accuracy from `1.00` to `0.88` due to additional unsupported inference.

---

## Databricks Evidence Screenshots

Sanitized Unity Catalog lineage, Vector Search index status, and MLflow evaluation comparison screenshots are archived under [`docs/databricks_artifacts/`](docs/databricks_artifacts/):

- Unity Catalog lineage: `lesson_metadata` / `silver_lesson_chunks` → two Vector Search Delta Sync indexes
- Vector Search index status: `Online`, `Delta Sync (Triggered)`, `185 rows indexed`
- MLflow experiments: `piano_rag_eval_v1`, `piano_rag_eval_v2`, and `Phase1_Flash_vs_Argon` metrics

---

## Project Structure and Privacy Boundary

Raw lesson audio, full transcripts, API keys, and GCP service-account credentials are excluded through `.gitignore`. The repository retains sanitized schemas, Golden Dataset files, and evaluation reports:

```text
piano-rag/
├── README.md
├── CLAUDE.md                                # Engineering specification and verification workflow
├── flowchart.md                             # Databricks implementation-flow snapshot
├── docs/
│   └── databricks_artifacts/                # Sanitized Databricks / MLflow screenshots
├── notebooks/
│   ├── 01_stt_whisper.py                    # Phase 1: Whisper 15-minute chunk transcription
│   ├── 02_stt_gcp_benchmark.py              # Phase 1: GCP STT quality benchmark
│   ├── 03_gemini_batch_correction.py        # Phase 1: Gemini domain-dictionary correction
│   ├── 04_silver_chunk_and_label.py         # Phase 2: Dual-layout chunking, controlled labeling, DQ gates
│   └── 05_vector_search_and_rag_eval.py     # Phase 2: Vector Search, 2×2, and V2 blind evaluation
├── data/
│   ├── golden/
│   │   ├── golden_rag_v1.jsonl              # Initial 16-question test set
│   │   └── golden_rag_v2.jsonl              # Revised test set verified across all 185 chunks
│   └── samples/
│       └── silver_chunks_sample.jsonl       # Sanitized first five Silver-table rows
└── eval/
    ├── batch_results_argon_vertex.json      # Phase 1 Vertex latency records
    ├── batch_results_flash_vertex.json
    └── reports/                             # Phase 1/2 CSV, MD, and JSONL evaluation details
```

---

## Engineering Pitfalls and Roadmap

- **Databricks Runtime dependency conflict:** installing deprecated `google-generativeai` downgraded `protobuf` from `6.33.5` to `5.29.6`, preventing Spark Connect from starting. Notebooks 04–05 now use native `requests` and PySpark with no external `%pip install`, eliminating the environment risk.
- **Reasoning-model API response format:** Databricks AI Gateway may return `message.content` as a list containing `reasoning` and `text` blocks instead of a plain string, and reasoning tokens count against `max_tokens`. `normalize_message_content()` and resilient line-by-line JSONL parsing resolve this issue.
- **Roadmap:** (1) add a reranker and similarity-score threshold to raise Chunk Recall@5 from `0.66` toward `≥0.85`; (2) extract notebook-inline prompts into versioned YAML files and add `pytest` regression tests; (3) extend the approach to additional personal domains such as fitness and surfing logs.
