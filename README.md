<div align="center">

# AsyncHandoff

[Project page](https://luomingshuang.github.io/AsyncHandoff/)

### Integrating Text-to-Motion Generation into Streaming Execution

**Respond while preparing. Connect at a future boundary. Play the full action. Continue from its history.**

[Method](#method) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Models & assets](#external-models-and-assets) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Project page](project/) · [Connector weights](checkpoints/)

![AsyncHandoff overview](assets/overview.svg)

</div>

AsyncHandoff integrates complete actions from a **frozen non-streaming T2M model** into an ongoing **frozen streaming T2M model**. A lightweight learned connector generates only the entry transition. The target follows through a separate path with its native features and frame order preserved; its terminal history conditions streaming continuation.

This repository contains the connector, analytic construction, training objectives, queue/player implementation, inference entrypoints, and evaluation code. Third-party generators, datasets, evaluator assets, and pretrained weights are obtained from their official sources below.

> **Release status.** Core numerical equivalence and CPU unit tests are verified. Full generator playback and training require external CUDA environments, generated capture data, and connector checkpoints. Checkpoint identities are documented; the two selected AsyncHandoff connector checkpoints are included under [`checkpoints/`](checkpoints/), while the original full-test caches are not bundled. See [asset availability](docs/ASSETS.md) before starting a long run.

## Method

```mermaid
flowchart LR
    T[Requested action] --> NS[Frozen non-streaming T2M]
    NS --> Y[Complete target Y]
    ST[Frozen streaming T2M] --> Q[Queued response]
    Q --> H[Reserved history H_a]
    H --> B[Learned entry connector]
    Y --> B
    B --> E[Entry bridge B]
    Y --> P[Full target playback]
    E --> P
    P --> HY[Target-tail history]
    HY --> C[Frozen streaming T2M]
    C --> F[Continuation]
    classDef stream fill:#e6f0f7,stroke:#397daa,color:#24445a;
    classDef bridge fill:#f0e8f6,stroke:#8651a2,color:#503265;
    classDef target fill:#fff0d9,stroke:#b46a24,color:#744315;
    classDef cont fill:#e9f1e5,stroke:#5b8853,color:#355132;
    class ST,Q,H,C stream;
    class B,E bridge;
    class NS,Y,P target;
    class HY,F cont;
```

1. **Respond:** the streaming generator supplies motion while the complete target is prepared.
2. **Prepare:** reserve a future queue boundary and construct an entry bridge from its motion history to the target.
3. **Queue:** validate the candidate, then commit the bridge and unchanged target behind the retained response.
4. **Take over:** playback reaches the reserved boundary and plays the bridge, then every target frame in order.
5. **Continue:** prefetch streaming motion from the target's final history while the target plays.

The main method is **entry connector + history-conditioned continuation**. Dual-end and later-recovery connectors in the reference tree are experimental controls, not additional modules in the main method.

### Connector at a glance

| Component | Role |
| :-- | :-- |
| Analytic base | A discrete cubic uses the final two history frames, first two source frames, and bridge length. Kinematic decoding reconstructs the deterministic gap. |
| Context encoder | Encodes boundary states, motion differences, mean source context, and duration. |
| Frame encoder | Encodes each analytic gap frame and its temporal code. |
| Feature sum + temporal block | Broadcasts context to gap frames, then applies a residual temporal convolution. |
| Bounded head | Predicts limited geometric/root corrections; the analytic prior also reaches the decoder directly. |
| Target bypass | Keeps the complete native target outside the learned output. |

**189,188 trainable parameters · 13-frame history · HumanML3D native 263-D · 20 Hz**

## Quick start

Python 3.10+ is required for the core. Use the Python/CUDA versions recommended by each external generator in separate environments when necessary.

```bash
git clone https://github.com/luomingshuang/Asynchandoff-2026-streaming-t2m.git
cd Asynchandoff-2026-streaming-t2m
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

# Core tests: no generator weights, datasets, or CUDA required.
pytest -q
python tools/check_release.py
```

The checkout includes two complementary layers:

```text
asynchandoff/       Readable core and public training/inference/evaluation entrypoints
reference/         Experiment implementations with traceable research module names
configs/           Frozen recipe and external-path example
provenance/        Source correspondence, checkpoint identities, reported observations
docs/              Asset preparation, training, evaluation and reproducibility details
tests/             Numerical equivalence, gradients, input integrity and metric checks
tools/             Asset preflight and release checks
```

Run commands from the repository root after an editable installation. `reference/` is intentionally retained in the source checkout: experiment entrypoints depend on it.

## External models and assets

| Asset | Official repository | Weights / setup |
| :-- | :-- | :-- |
| FloodDiffusion — streaming backbone | [AlayaLab/FloodDiffusion](https://github.com/AlayaLab/FloodDiffusion) | [Official download bundle](https://huggingface.co/ShandaAI/FloodDiffusionDownloads) · [model card](https://huggingface.co/ShandaAI/FloodDiffusion) |
| MotionGPT3 — non-streaming provider | [OpenMotionLab/MotionGPT3](https://github.com/OpenMotionLab/MotionGPT3) | [Official weights](https://huggingface.co/OpenMotionLab/motiongpt3) |
| MotionHiFlow — non-streaming provider | [ai-lh/MotionHiFlow](https://github.com/ai-lh/MotionHiFlow) | [Official weights](https://huggingface.co/heng-li/MotionHiFlow) · [preparation script](https://github.com/ai-lh/MotionHiFlow/blob/main/prepare.sh) |
| SALAD — non-streaming provider | [seokhyeonhong/salad](https://github.com/seokhyeonhong/salad) | [Official download instructions](https://github.com/seokhyeonhong/salad#-evaluation--pre-trained-weights) |
| HumanML3D | [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) | Follow the dataset's own access and preparation instructions. |
| Text–motion evaluator / GloVe | [EricGuo5513/text-to-motion](https://github.com/EricGuo5513/text-to-motion) | Also linked by FloodDiffusion's official preparation instructions. |

External assets retain their upstream terms. No third-party model binaries or dataset archives are rehosted here. Some upstream weights require accepting access conditions on their original hosting site.

Configure asset roots using [configs/paths.env.example](configs/paths.env.example):

```bash
# Edit these variables to point to assets you have prepared.
source configs/paths.env.example
python tools/check_assets.py --scope core
python tools/check_assets.py --scope playback
```

The reference FD adapter targets the recorded HumanML3D model/VAE layout, with **10 denoising steps and guidance 5**. It does not automatically substitute a newer upstream model. See [docs/ASSETS.md](docs/ASSETS.md) for the exact layout.

## Connector checkpoints

| Checkpoint | Intended use | Selected update |
| :-- | :-- | --: |
| [Base connector](checkpoints/base_connector.pt) | Entry + history playback | 800 |
| [Jerk-aware connector](checkpoints/jerk_aware_connector.pt) | Entry-output evaluation | 1000 |

Both are approximately 0.73 MiB. Verify [SHA-256 and roles](checkpoints/manifest.json). Run `python tools/install_connectors.py` for the reference-script paths, or pass the file directly to `--checkpoint`. These are the exact selected paper artifacts; no retraining was performed for release.

## Training

Only the connector is optimized; both generators and the metric encoders remain frozen. Training is separated into domain adaptation, semantic refinement, and optional jerk-aware loss refinement:

```bash
# Requires prepared train/validation captures and initialization assets.
python -m asynchandoff.train --stage domain
python -m asynchandoff.train --stage base
python -m asynchandoff.train --stage jerk-aware --variant loss_only
```

| Stage | Implementation | Purpose |
| :-- | :-- | :-- |
| Domain adaptation | `reference/research_v200_fd_domain/train.py` | Train on captured streaming boundaries; 800 updates. |
| Base connector | `reference/research_v216_semantic_connector/train_no_attention.py` | Shared semantic refinement; 1,200 updates; selected update 800 used in playback. |
| Jerk-aware connector | `reference/research_v248_jerk_connector/train.py` | Loss refinement; 1,200 updates; selected update 1,000 used in entry-output evaluation. |

Training uses **768 generated training clips and 96 validation clips**, from **256/32 caption families** across the three providers. Mirrored family IDs stay in the same split. Test families are excluded from optimization and checkpoint selection. The shared checkpoint is evaluated across providers that appear in training; this is not an unseen-provider claim.

The two selected checkpoints are **not interchangeable**. The original foot-motion penalty indexing is retained for consistency with the recorded jerk-aware experiment. The `c2_window` variant is a diagnostic control, not the reported loss-only model.

For capture schemas, initialization dependencies, losses, and safe resumption, read [docs/TRAINING.md](docs/TRAINING.md).

## Inference

**Output postprocessing is on by default.** Both commands below retain their raw
native output and additionally export `*.processed.npz` for visualization, with
de-jittering, SO(3) smoothing, anatomical IK and floor clearance. Set
`ASYNCHANDOFF_SMPLH_MODEL` to a licensed `SMPLH_NEUTRAL.npz` and install
`pip install -e '.[mesh]'` for the full mesh reconstruction used in the project
videos. Without that asset the explicitly labelled `skeletal-22` profile exports
joints and rotations. Append `--no-postprocess` for native-only output.

Postprocessing is an output stage after generation, with separately recorded
cost; it does not alter generator history, target features, admission checks, or
the paper's frozen timings and results. See [profiles, settings and examples](docs/POSTPROCESSING.md).

### Build a screened entry transition

Inputs are **unnormalized native HumanML3D features**, not SMPL parameters or joint positions:

- `history.npy`: `[13, 263]`, the motion immediately before the proposed entry boundary.
- `target.npy`: `[T, 263]`, the complete adapted target, `T >= 3`.
- `connector.pt`: a compatible AsyncHandoff state dictionary/checkpoint.

```bash
python -m asynchandoff.infer \
  --history history.npy \
  --target target.npy \
  --checkpoint checkpoints/base_connector.pt \
  --output runs/example/bridge_and_target.npy
```

The ordered gap search is `[4, 6, 8, 12, 16, 24, 32]`. The first physically admitted candidate is selected. The output is `[bridge; target]`; target features remain exactly equal to the input target. A JSON sidecar records all attempted lengths and admission checks. If none passes, the command records rejection and does not silently emit an invalid transition. Existing outputs are not overwritten.

### Run entry + history playback

This command uses the released queue/player and pure-history runtime, with the official FD backbone and a cached complete target:

```bash
python -m asynchandoff.playback \
  --target target.npy \
  --checkpoint checkpoints/base_connector.pt \
  --text "Jump forward once." \
  --ready-after 1.0 \
  --token-length 40 \
  --output runs/example/playback.npz
```

`--ready-after` replays target readiness in seconds. It is an integration example, **not a measurement of fresh non-streaming inference latency**. Supply the recorded token length when replaying an experiment, since it determines the finite observation horizon. The NPZ/JSON outputs retain displayed motion, frame ownership, timing events, fallback and holds.

For live integration, replace the cached future with a provider future returning the same native-target payload. Provider generation remains in the upstream environment. History continuation is prefetched from the committed target's final 13 frames; the target itself is not regenerated or blended.

## Evaluation

### Lightweight metric utilities

```bash
# NPZ keys: text and motion, paired [N, D] embeddings in the fixed query order.
python -m asynchandoff.evaluate retrieval \
  --embeddings embeddings.npz --output runs/retrieval.json

# Unnormalized world-space [T, 22, 3] joint positions at 20 Hz.
python -m asynchandoff.evaluate kinematics \
  --joints joints.npy --output runs/kinematics.json
```

Retrieval uses complete **32-way text-to-motion pools**, reports RTop1/2/3, and records how many samples lie outside complete pools. The kinematic utility reports whole-sequence P95 joint jerk, near-floor sliding and penetration. Undefined sliding masks remain `null`, not zero.

### Paper evaluation paths

| Observation | Entry point | Important distinction |
| :-- | :-- | :-- |
| Fixed-history entry-output | `reference/research_v250_candidate_full/audit.py` | Jerk-aware checkpoint; first GT-length native prefix; official FD fallback on rejection. |
| Base/analytic entry controls | `reference/research_v244_matched_entry_full/audit.py` | Matched sources, histories, gaps and gates. |
| Full-test entry + history playback | `reference/research_v300_history_return/run.py` | Base checkpoint; cached targets and replayed readiness; finite MotionGPT3 actions. |
| GPU embedding cache and aggregation | `reference/research_v300_history_return/worker.py` | Exact-length batches, TF32 disabled, CPU/GPU parity and raw-record hash checks. |
| Dual-end playback controls | `reference/research_v229_parallel_full_runtime/` | Retained controls, not the proposed pure-history method. |

These scripts require the registered query plans and caches described in [docs/EVALUATION.md](docs/EVALUATION.md). Full-test runs are **not** launched by installing or testing the package.

### Reading the reported results

- Three-provider **entry-output** evaluation reports **1.95–3.26 percentage-point R@1 gains** over the matched streaming baseline.
- The separate finite MotionGPT3 **entry + history playback** observation reports **96.93% complete target delivery** and a **2.27-point R@1 gain** over its FD reference.
- Playback interruptions and mixed jerk results remain in the reported evidence. Semantic alignment, complete delivery, frame availability and smoothness are different measurements.

These statements describe completed experiments; the code release does not turn them into a fresh rerun or combine their different checkpoints and observation windows. The source result snapshot is in [provenance/reported_comparison.json](provenance/reported_comparison.json).

## Reproducibility

- [Asset locations and availability](docs/ASSETS.md)
- [Training, captures and checkpoint lineage](docs/TRAINING.md)
- [Evaluation scopes, denominators and metrics](docs/EVALUATION.md)
- [Paper-to-code map and release changes](docs/REPRODUCIBILITY.md)
- [Source correspondence and checksums](provenance/source_manifest.json)

The public core is tested against the retained connector implementation with identical state dictionaries, including nonzero learned corrections. The resource-admission adapter is portable and does not reproduce the original laboratory GPU scheduling environment. Host timing must therefore be measured and disclosed again on a new machine.

## Acknowledgements

We thank the authors of FloodDiffusion, MotionGPT3, MotionHiFlow, SALAD, HumanML3D, and the text–motion evaluation tools. Please cite their work when using those components. Upstream models and code remain in their official repositories.

## License

Our implementation is released under the [MIT License](LICENSE). External models, datasets, pretrained weights and evaluator assets are governed by their own licenses and access conditions.
