# Phase 1 Correction-Model Blind Evaluation: Flash vs. Argon

- Judge model: `databricks-gpt-oss-120b` (cross-family evaluation with alternating odd/even lesson A/B assignment)
- Sample size: 10 complete lessons

| model | wins | avg_chars | faithfulness | terminology | detail_preservation | structure_and_timestamps | overall_avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flash | 3 | 2897.7 | 4.4 | 4.8 | 3.8 | 4.4 | 4.35 |
| argon | 7 | 5083.5 | 4.4 | 4.9 | 4.9 | 4.8 | 4.75 |

## Per-Lesson Decision Summary

| stem | winner | flash_detail_preservation | argon_detail_preservation | reason |
| --- | --- | --- | --- | --- |
| 20260701_鋼琴78_雅婷 | flash | 4 | 5 | Version A is more faithful to the source transcript and introduces no concepts not mentioned. It condenses details slightly, but best preserves key teaching information and timestamps. |
| 20260720_鋼琴79_雅婷 | argon | 4 | 5 | Version A better preserves the original teaching detail, uses correct piano terminology, and provides complete timestamps and clear structure, making it the strongest RAG source. |
| 20260729_鋼琴80_雅婷 | flash | 4 | 5 | Version A has clear structure, complete timestamps, and strong preservation of key details, making it better suited to RAG knowledge-base construction. |
| 20260810_鋼琴81_雅婷 | argon | 4 | 5 | Version A preserves more original teaching detail and timestamps and provides more complete terminology and fingering explanations. |
| 20260824_鋼琴82_雅婷 | argon | 3 | 5 | Version B is more complete in faithfulness, domain terminology, detail preservation, and timestamp structure, making it better suited to RAG knowledge-base construction. |
| 20260915_鋼琴83_雅婷 | argon | 4 | 5 | Version A preserves more original teaching detail and has clearer structure, making it better suited to RAG. |
| 20260915_鋼琴84_雅婷 | argon | 4 | 5 | Version B retains more detail and complete timestamps. Although it contains slight speculation, it is more suitable for the knowledge base overall. |
| 20261007_鋼琴85_雅婷 | argon | 4 | 5 | Version A preserves more original teaching detail and provides complete timestamps, making it better suited to RAG knowledge-base construction. |
| 20261025_鋼琴86_雅婷 | flash | 3 | 4 | Version A is stronger in faithfulness and structural clarity, introduces less unsupported original content, and is better suited as a RAG knowledge-base source. |
| 20261108_鋼琴87_雅婷 | argon | 4 | 5 | Version A is more complete in detail preservation and structural clarity, making it better suited to RAG knowledge-base construction. |
