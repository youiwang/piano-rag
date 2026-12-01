# Piano RAG 2×2 Retrieval and Generation Evaluation Report

- Generation model: `databricks-llama-4-maverick`
- Judge model: `databricks-gpt-oss-120b`
- Test-set size: 16 questions

| run_name | recall_at_5_chunk | recall_at_5_lesson | citation_accuracy | format_compliance | abstention_accuracy | groundedness | correctness | relevance | p50_latency_s | p95_latency_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1_gte_ANN | 0.2667 | 0.4889 | 0.875 | 1.0 | 1.0 | 0.85 | 0.5375 | 0.9375 | 3.62 | 6.55 |
| B2_gte_HYBRID | 0.5333 | 0.7889 | 1.0 | 1.0 | 1.0 | 0.6875 | 0.6125 | 0.9625 | 3.92 | 6.25 |
| B3_qwen3_ANN | 0.6111 | 0.7111 | 0.9375 | 1.0 | 1.0 | 0.8875 | 0.6875 | 0.9625 | 3.24 | 5.05 |
| B4_qwen3_HYBRID | 0.6556 | 0.7556 | 0.9375 | 1.0 | 0.0 | 0.825 | 0.625 | 0.95 | 3.69 | 7.6 |
