# AsyncHandoff connector checkpoints

These are the exact selected paper checkpoints, not newly retrained replacements. Each is approximately 0.73 MiB and contains only the model state, selected update and validation metadata. No generator, dataset or optimizer state is bundled.

| File | Use | Update |
| --- | --- | ---: |
| [base_connector.pt](base_connector.pt) | Entry + history playback | 800 |
| [jerk_aware_connector.pt](jerk_aware_connector.pt) | Entry-output quality evaluation | 1000 |

Verify SHA-256 using [manifest.json](manifest.json). Both generators remain frozen. Do not use the jerk-aware checkpoint to relabel the recorded base-playback results.

From the repository root, run `python tools/install_connectors.py` to install verified copies at the reference scripts' expected paths. Existing mismatched files are never overwritten. For the public inference CLI, point `--checkpoint` directly to either file here.
