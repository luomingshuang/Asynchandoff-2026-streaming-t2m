# Paper-to-code correspondence

## Public core

| Paper operation | Readable implementation |
| --- | --- |
| Relative-root reconstruction and derived velocities | `asynchandoff/geometry.py` |
| Analytic gap and kinematic decoder | `asynchandoff/analytic.py` |
| Base learned entry connector | `asynchandoff/connector.py` |
| Jerk-aware checkpoint architecture | `asynchandoff/jerk_connector.py`, `jerk_boundary.py` |
| Causal completed-time reservation policy | `asynchandoff/scheduling.py` |
| Screened entry inference | `asynchandoff/infer.py` |
| Entry + history playback | `asynchandoff/playback.py` |
| Training launcher | `asynchandoff/train.py` |
| Retrieval and kinematic utilities | `asynchandoff/evaluate.py` |

## Traceable implementation

The `reference/` tree retains original research namespaces so that cross-file dependencies and checkpoint lineage can be followed. Historical names are provenance, not separate proposed methods. The source manifest records original and released file hashes. File relocations change path lookup; numerical operations, loss functions and admission thresholds are preserved.

Two infrastructure changes are explicit:

1. Original machine paths are replaced with `asynchandoff.paths.resolve_path` and environment variables.
2. Laboratory-specific GPU admission is replaced with a non-preemptive public adapter. Timing isolation is not claimed equivalent.

The pure-history runtime was originally stored under a completed-ablation snapshot and executed with the `research_v300_history_return` namespace. The release restores that importable namespace. The source manifest records both paths.

## Dependency scope

Reference modules include older framework helpers needed by the retained runtime and evaluator. Their presence does not make source editing, iterative latent optimization, or an exit connector part of the main method. Follow the public entrypoints for the intended path.

The reference controller reserves a materialized future queue endpoint after requesting a minimum lead. A queue that already extends farther is retained. Candidate commitment checks executable history under a lock. Identical held history can remain compatible after its original index has elapsed, and those holds still count as unserved time. The initial history return and later refill prefix screening have different guards; neither adds a learned exit bridge.

## Validation performed for this release

- Exact output equivalence between public and reference connector implementations with identical weights, including nonzero learned corrections.
- Base and jerk-aware parameter/state compatibility.
- Finite gradients, protected input arrays and unchanged target concatenation.
- History contract, causal reservation, incomplete retrieval-pool counts and undefined sliding handling.
- Python syntax/import checks and accidental weight/credential scan.

These checks do not rerun the paper's frozen experiments. Full training, generator execution and GPU evaluation remain asset-dependent and are not represented as newly completed experiments.

## Citation

Use the manuscript's final bibliographic record when available. No accepted venue, DOI or arXiv identifier is invented in this release. Please also cite the upstream generators, dataset and evaluation tools you use.
