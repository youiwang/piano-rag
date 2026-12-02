# Piano RAG — Databricks Implementation Flow Snapshot

> This diagram describes the execution flow represented by the notebooks in this GitHub repository.
> Databricks workspaces may use different endpoint names, notebook cell layouts, or scheduling configurations.
> Where they differ, notebook output, Unity Catalog assets, and MLflow runs are authoritative.

```mermaid
flowchart TD
    subgraph SRC["0. Source Inputs and Phase 1 STT"]
        A1["10 piano lessons"]
        A2["Whisper / GCP STT baselines"]
        A3["Gemini Flash vs. Argon correction comparison"]
        A4["lesson_metadata.csv"]
        A1 --> A2 --> A3
        A3 --> T1["Argon-corrected transcripts<br/>.txt"]
        A4 --> META["Metadata ETL<br/>integer lesson_no + piece_label"]
    end

    subgraph NB4["1. Silver Pipeline (Notebook 04)"]
        T1 --> P1["Dual-layout regex parsing<br/>separate ### headings / inline timestamps"]
        P1 --> P2["Separate transcript and summary blocks"]
        P2 --> L1["Full-lesson context + lesson-specific piece candidates"]
        META -. "integer lesson_no join" .-> L1
        L1 --> L2{"Controlled-vocabulary check"}
        L2 -->|"matches candidates ∪ general_or_technique"| M1["Assemble embedding_text prefix"]
        L2 -->|"no match"| M2["general_or_technique fallback<br/>needs_review=True"]
        M2 --> M1
        M1 --> DQ{"DQ Assertion Gate"}
        DQ -->|"FAIL"| STOP["Block write and list anomalies"]
        DQ -->|"PASS"| SILVER[("workspace.piano_rag.silver_lesson_chunks<br/>Delta + CDF + PK: chunk_id")]
        SILVER --> EXP["Sanitized JSONL backup"]
    end

    subgraph NB5VS["2. Gold Vector Search (Notebook 05)"]
        SILVER --> PK["PRIMARY KEY constraint and CDF configuration"]
        PK --> EP["Mosaic AI Vector Search Endpoint"]
        EP -->|"Triggered Delta Sync"| IDXQ[("Index A<br/>qwen3-embedding-0-6b")]
        EP -->|"Triggered Delta Sync"| IDXG[("Index B<br/>gte-large-en")]
    end

    subgraph V1["3. V1 Golden Dataset and 2×2 Evaluation"]
        SILVER -->|"sample Silver chunks"| G1["LLM draft of five question types"]
        G1 --> G2["Human spot-check and HITL refinement"]
        G2 --> GOLD1[/"golden_rag_v1.jsonl"/]

        GOLD1 --> RUN1["2×2 RAG Runner<br/>GTE / Qwen3 × ANN / HYBRID"]
        IDXQ -->|"top_k=5"| RUN1
        IDXG -->|"top_k=5"| RUN1
        RUN1 --> GEN1["Generate answers<br/>use the endpoint-selected model actually recorded"]
        GEN1 --> DET1["Deterministic checks<br/>Recall / Citation / Format / Abstention"]
        GEN1 --> JUDGE1["Cross-family LLM judge<br/>Groundedness / Correctness / Relevance"]
        DET1 --> ML1["MLflow piano_rag_eval_v1<br/>CSV / MD / JSONL"]
        JUDGE1 --> ML1
    end

    subgraph AUDIT["4. V1 Anomaly Audit"]
        ML1 --> AU0[/"B4 abstention_accuracy = 0.00"/]
        AU0 --> AU1["Inspect row-level JSONL"]
        AU1 --> AU2["Golden Dataset False Unanswerable"]
        AU1 --> AU3["Accurate retrieval misclassified as abstention failure"]
        AU1 --> AU4["Citation accuracy coupled to abstention"]
        AU1 --> AU5["Judge Label Anchoring Bias"]
    end

    subgraph V2["5. V2 Correction and Verification (Notebook 05)"]
        SILVER -->|"scan 100% of Silver chunks"| NEG["Full-corpus keyword negative verification"]
        NEG --> GOLD2[/"golden_rag_v2.jsonl<br/>retain only zero-match unanswerable questions"/]
        GOLD2 --> RUN2["V2 controlled evaluation"]
        IDXQ -->|"top_k=5"| RUN2
        RUN2 --> GEN2["Llama Maverick baseline + reasoning-model comparison"]
        GEN2 --> DET2["Decoupled deterministic metrics<br/>citation is independent of abstention"]
        GEN2 --> JUDGE2["Blind groundedness judge<br/>hide answerability / expected_facts"]
        DET2 --> ML2["MLflow piano_rag_eval_v2<br/>actual gen_model, latency, and metrics"]
        JUDGE2 --> ML2
    end

    AUDIT --> V2

    classDef data fill:#f7fbff,stroke:#333,stroke-width:2px,color:#111;
    classDef gate fill:#fff4df,stroke:#333,stroke-width:2px,color:#111;
    classDef storage fill:#eef8ee,stroke:#333,stroke-width:2px,color:#111;
    class SILVER,IDXQ,IDXG,GOLD1,GOLD2,ML1,ML2 storage;
    class DQ,L2 gate;
    class T1,META,EXP data;
```
