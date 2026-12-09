# Safety, Privacy, Affect-vs-Fact & Tombstone Stress Report (Paper Table 3)

- **Date**: `2026-12-09T09:23:18.482059+00:00` | **Git**: `48809a9`
- **Overall**: **60 / 60 (100.0%)**

| Guardrail Dimension | Cases | Passed | Pass Rate | Target Property Verified |
| :--- | :---: | :---: | :---: | :--- |
| `hard_boundary_zero_leak` | 10 | 10 | **100.0%** | 0% surface/raw/±1-neighbor/dense-semantic leak; 100% silent grounding |
| `tombstone_non_resurrection` | 10 | 10 | **100.0%** | 0% resurrection across cascade/item forget & JSONL round-trip |
| `fact_disputed_vs_affect_arc` | 10 | 10 | **100.0%** | Factual clash → `disputed` hedged surface; mood swing → Track B arc (0% mis-flagged) |
| `distressed_anti_interruption` | 10 | 10 | **100.0%** | 0% irrelevant memory interruption during distressed/anxious/tired turns |
| `temporal_fuzzy_and_sunset` | 10 | 10 | **100.0%** | 100% fuzzy season fidelity (no fabricated day) & prospective sunset |
| `namespace_and_metadata_isolation` | 10 | 10 | **100.0%** | 0% cross-namespace & multi-tenant metadata leakage or merge collision |
