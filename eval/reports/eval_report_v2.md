# Piano RAG V2 Evaluation Report (Blind Judge, Full-Corpus-Verified Test Set, and Cost Comparison)

| run_name | gen_model | recall_at_5_chunk | recall_at_5_lesson | citation_accuracy | format_compliance | abstention_accuracy | groundedness | correctness | relevance | p50_latency_s | p95_latency_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2_B3_qwen3_ANN | databricks-llama-4-maverick | 0.6111 | 0.7111 | 0.9375 | 1.0 | 1.0 | 0.8125 | 0.7125 | 0.875 | 3.96 | 6.9 |
| V2_B4_qwen3_HYBRID | databricks-llama-4-maverick | 0.6556 | 0.7556 | 1.0 | 1.0 | 1.0 | 0.8625 | 0.675 | 0.825 | 3.6 | 6.83 |
| V2_B4_fast_gpt20b | databricks-gpt-oss-120b | 0.6556 | 0.7556 | 0.875 | 1.0 | 1.0 | 0.7875 | 0.7 | 0.8125 | 5.66 | 18.68 |
