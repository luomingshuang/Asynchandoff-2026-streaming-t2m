# Training recipe and checkpoint lineage

## Data and boundaries

Training captures contain 768 clips from 256 caption families; validation contains 96 clips from 32 families. Each family contributes one generated source per provider. Mirrored identifiers are grouped by the canonical family ID. Official test families are checked against the training/capture records and excluded.

The record format read by the semantic and jerk-aware scripts is:

```json
{
  "records": [
    {
      "name": "family_identifier",
      "provider": "motiongpt3",
      "split": "train",
      "raw_path": "capture/motiongpt3/q0000.npz",
      "raw_SHA256": "sha256_of_the_npz_file",
      "source_record": {"tokens": ["token/POS"]}
    }
  ]
}
```

Place this at `reference/research_v200_fd_domain/capture_manifest.json`. Each NPZ contains `entry_history`, `source`, `exit_history`, `exit_future`, and the recorded FD output. Histories have 13 native frames. The captured source has 112 frames; sampled training crops are 40, 64, 80 or 96 frames. The retained source dataset and capture manifests are required to reproduce the reported run.

The original capture code is `reference/research_v200_fd_domain/capture.py`; it reads an existing generated-source manifest at `research_v158_source_residual/teacher_train_pairs/manifest.json`. Source records contain `backend`, `name`, `text`, `tokens`, `split`, `path`, and `SHA256`. Native sources are generated with the upstream providers before FD boundary capture. This source release does not include the original generated caches.

To execute a reference module directly:

```bash
export PYTHONPATH="$PWD:$PWD/reference:${PYTHONPATH:-}"
python -m research_v200_fd_domain.capture --help
```

Read the module's CLI before starting GPU work. Training commands are explicit opt-in actions; none run during installation.

## Stages

1. **Domain adaptation:** `research_v200_fd_domain/train.py`, 800 updates, physical supervision on FD-domain boundaries. It initializes the connector from zero output corrections and reads normalization from the preceding checkpoint at `research_v158_source_residual/v4/best.pt`. Only its mean/std buffers are read by this domain stage. The preparation helper can construct this statistics-only artifact from matching normalization arrays; it is not a pretrained connector.
2. **Base semantic refinement:** `research_v216_semantic_connector/train_no_attention.py`, 1,200 updates, warm start from `research_v200_fd_domain/best.pt`. Selected update 800 is the reported base playback connector.
3. **Jerk-aware loss refinement:** `research_v248_jerk_connector/train.py`, 1,200 updates, warm start from the selected base connector. `VARIANT=loss_only` is the reported entry-output variant; selected update 1,000. `c2_window` is retained only as a separate envelope diagnostic.

Semantic refinement uses eight distinct caption families per batch, 24 batch negatives excluding those families, the fixed negative bank, and frozen text/motion encoders. AdamW uses learning rate `1e-4`, weight decay `1e-4`, and gradient clipping at 3. The scripts contain the exact objectives and validation selection rules. Do not infer checkpoint identity from architecture alone.

## Objective implementation

The connector is supervised through the composed sequence. Physical terms measure acceleration, root acceleration, jerk, near-floor sliding, penetration/floor violations and bone-length consistency. Semantic terms compare frozen motion embeddings against source embeddings and text–motion rankings, including whole-sequence consistency.

Exit examples are training augmentation with physical supervision. Their presence does not mean that the main entry-plus-history executor invokes an exit connector.

The jerk-aware experiment retains the original foot-motion regularizer exactly, including its coordinate indexing. It is not silently replaced by a height-only formulation. A correction would define a new experiment and checkpoint, not the reported one.

## Selected artifacts

| Use | Selected update | SHA-256 |
| --- | ---: | --- |
| Base playback | 800 | `c49b0d746f61173f14299a873ac5aa9cbe4f962574defa2e12b8f2babca81a20` |
| Jerk-aware entry output | 1000 | `f68267f6740fb3bdf987fb215f05b592777d535cce93af1bffe9f74bed90648b` |

Reference evaluation scripts check these hashes before labelling a run as the recorded configuration. Newly trained weights will usually have different serialization hashes; record them as a new run rather than bypassing the check and treating them as the original experiment.

## Preserving completed work

The public launcher refuses to start over existing checkpoint/progress files. Existing experimental caches and frozen result folders should be mounted read-only. Resume only where the underlying script explicitly supports verified cache reuse; do not delete failure records to make a run appear complete.

## Preparing a new training run

Generate native `[112,263]` float32 sources with the official provider environments. Prepare a JSON list containing `backend`, `name`, `text`, `tokens`, `split`, and an absolute `path` for each source.

```bash
python tools/prepare_training.py sources --records my_sources.json
python tools/prepare_training.py normalization --mean Mean.npy --std Std.npy
export PYTHONPATH="$PWD:$PWD/reference:${PYTHONPATH:-}"
python -m research_v200_fd_domain.capture --help
# Use the displayed provider/GPU arguments for all three providers.
# After all three captures are complete:
python tools/prepare_training.py merge-captures
python -m asynchandoff.train --stage domain
python -m asynchandoff.train --stage base
python -m asynchandoff.train --stage jerk-aware --variant loss_only
```

The helper checks shape, finite values, hashes, test-family exclusion, provider counts and canonical-family splits. Exact replay requires the original sources, captures and normalization buffers. Regenerated provider samples produce a new run even when the architecture and recipe are unchanged.
