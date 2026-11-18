# Traceable experiment source

Start from the root README and public `asynchandoff` entrypoints. This tree keeps original module names for paper correspondence. It is not a set of separate proposed methods.

Training: `research_v200_fd_domain` → `research_v216_semantic_connector` → optional `research_v248_jerk_connector`.

Main runtime: `research_v300_history_return/runtime.py`, with the guarded player and shared entry bridge factory.

Evaluation: `research_v250_candidate_full/audit.py` for jerk-aware entry output; `research_v300_history_return/worker.py` for cached history-return scoring.

External assets and recorded caches are required. No upstream weights, full-test result folders, GPU manager, or private service credentials are included. The two author-trained connectors are in the repository-level checkpoints folder. Machine paths are relocated; the resource adapter is public and non-preemptive. See the source manifest and reproducibility documentation.
