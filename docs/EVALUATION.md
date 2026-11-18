# Evaluation: keep the observation scopes separate

## Entry-output evaluation

- One fixed initial history and the same complete target per case.
- Jerk-aware checkpoint for the reported improved entry-output result.
- Seven ordered bridge lengths; first physical pass, no test-time semantic reranking.
- On rejection, retain the same cached FD fallback.
- Score the first GT-length **native output prefix**, including the bridge and fallback.
- This is neither a target-only semantic score nor a real-time delivery test.

Entry implementation: `research_v250_candidate_full/audit.py`. The preceding base and analytic comparison is in `research_v244_matched_entry_full/audit.py`. Cache loading and equal-length observation are in `research_v214_table2_local_boundaries/`.

## Actual playback evaluation

The main history-only experiment uses finite MotionGPT3 actions, the base checkpoint, cached targets and replayed target-readiness times. It records the actual displayed motion on the 20 Hz wall grid. The initial response, bridge onset, first target frame, full target delivery and continuation supply have different meanings and timestamps.

```bash
export PYTHONPATH="$PWD:$PWD/reference:${PYTHONPATH:-}"
# Requires the original cache layout, query plan and selected checkpoint.
PROVIDER=motiongpt3 SHARD=0 ABLATION_GPU=0 \
  python -m research_v300_history_return.run
# The other shard uses SHARD=1 and an explicitly selected idle GPU.
python -m research_v300_history_return.worker
```

The original worker's query plan contains 4,370 valid records. Retrieval uses 136 complete 32-way pools (4,352 records); the remaining 18 valid records are retained in applicable distributional/physical statistics. Keep the query order, evaluator, raw hashes and observation transform fixed. Do not shuffle cases before assigning retrieval pools.

The worker groups GPU embeddings by exact sequence length, disables TF32, checks a CPU/GPU parity subset, and caches embeddings incrementally. It does not regenerate motion. Original cached sources are looked up in the retained `research_v229_parallel_full_runtime`, `research_v243_full_resume`, and `research_v246_parallel_resume` trees. The full reference-embedding cache resides in `research_v253_incremental_scoring`.

## Metrics

| Metric | Definition / interpretation |
| --- | --- |
| RTop1/2/3 | Text query retrieves its paired generated-motion embedding in a fixed 32-way pool. |
| Complete target delivery | All target indices `0..M-1` are displayed in order. Content identity alone does not establish delivery. |
| Unserved time | Wall-grid time without newly supplied motion, including held poses. It is not the initial target-generation wait. |
| First response | First newly supplied streaming response; distinct from first target display. |
| Whole-episode jerk | Per-episode P95 joint jerk in m/s³, averaged across episodes. It differs from bridge-local controlled-stencil jerk. |
| Sliding | Near-floor foot speed in m/s using the recorded mask; undefined masks remain missing, with counts disclosed. |
| Penetration | Fraction of foot samples below the recorded height threshold; report whether displayed as a fraction or percent. |

The lightweight public evaluation CLI handles paired embeddings and single-sequence kinematics. Full FID/diversity/official retrieval aggregation remains in the reference worker using the external frozen evaluator. Do not compare a different observation window or encoder against the paper's numbers as if it were the same benchmark.

## Controls and negative results

- **History-only:** learned entry; direct target-history return; no exit or later recovery connector.
- **Learned dual-end:** additional return connector, retained as a control.
- **Analytic dual-end:** analytic bridges with its own admitted boundaries.
- **Initial exit bypass:** no initial exit bridge, but later recovery bridges remain. This is not history-only.
- **No exit prefetch:** a dual-end timing control, not an isolated pure-history ablation.
- **FD reference:** separately identified streaming reference; retain its cohort/protocol.

Matched executor interventions can accept different boundaries. For a fair local connector comparison, use identical captured boundaries and the same candidate budget, and disclose common-feasible coverage. Preserve all rejected entries, interrupted delivery, undefined contacts, and adverse jerk outcomes.

## Timing on a new machine

The public GPU adapter checks for an idle requested device and never controls other processes. It samples competing compute but does not reproduce the original laboratory scheduler or guarantee identical timing isolation. New-machine timings are new measurements and must state hardware, warmup, model settings and resource monitoring. Cached-readiness replay cannot establish fresh provider latency.
