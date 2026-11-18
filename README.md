<div align="center">

# AsyncHandoff

### Integrating Text-to-Motion Generation into Streaming Execution

**Respond while preparing · Connect at a future boundary · Play the full action · Continue from its history**

[![Project page](https://img.shields.io/badge/Project-page-23706a?style=flat-square)](https://luomingshuang.github.io/AsyncHandoff/)
[![Supplementary](https://img.shields.io/badge/Supplementary-PDF-b46a24?style=flat-square)](https://luomingshuang.github.io/AsyncHandoff/assets/supplementary.pdf)
[![Weights](https://img.shields.io/badge/Connector-weights-8651a2?style=flat-square)](checkpoints/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-397daa?style=flat-square)](#quick-start)
[![License](https://img.shields.io/badge/License-MIT-5b8853?style=flat-square)](LICENSE)

<img src="assets/teaser.gif" width="840" alt="Three non-streaming T2M models handing complete actions into one continuous FloodDiffusion stream">

<sub>Three frozen non-streaming T2M models (SALAD · MotionHiFlow · MotionGPT3), each handing complete actions into one persistent FloodDiffusion stream.<br>Real playback timing, no cuts. Rendered after de-jittering and anatomical IK — <a href="#output-postprocessing">details</a>.</sub>

[Highlights](#highlights) · [Method](#method) · [Demos](#demos) · [Quick start](#quick-start) · [Inference](#inference) · [Training](#training) · [Evaluation](#evaluation) · [Reproducibility](#reproducibility)

</div>

---

## Highlights

| | |
| :-- | :-- |
| 🧩 **Two frozen generators, one small connector** | A streaming T2M model (FloodDiffusion) keeps the character moving; a non-streaming T2M model prepares the complete action. Only a **189,188-parameter** entry connector is trained. |
| 🎯 **The action is played as generated** | The adapted target bypasses the network: every native frame is played in order — no truncation, blending or regeneration. |
| ⏱️ **Asynchronous by design** | The bridge is prepared ahead against a reserved future boundary, screened, committed atomically, and taken over when playback reaches it. |
| 🔁 **History-conditioned continuation** | The target's last 13 frames condition the streaming model; the main method uses no exit connector. |
| 📈 **Reported results** | **+1.95–3.26 pp R@1** entry-output gains over matched streaming across three providers; **96.93 %** complete target delivery in actual MotionGPT3 playback. |

## Method

<div align="center"><img src="assets/overview.svg" width="900" alt="AsyncHandoff overview"></div>

1. **Respond** — the streaming generator supplies motion while the complete target is prepared.
2. **Prepare** — reserve a future queue boundary and construct an entry bridge from its motion history to the target.
3. **Queue** — validate the candidate, then commit the bridge and unchanged target behind the retained response.
4. **Take over** — playback reaches the reserved boundary and plays the bridge, then every target frame in order.
5. **Continue** — prefetch streaming motion from the target's final history while the target plays.

The main method is **entry connector + history-conditioned continuation**. Dual-end and later-recovery connectors in the reference tree are experimental controls, not additional modules of the main method.

<details>
<summary><b>Data flow diagram</b></summary>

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
</details>

### Connector at a glance

| Component | Role |
| :-- | :-- |
| Analytic base | A discrete cubic uses the final two history frames, first two source frames, and bridge length. Kinematic decoding reconstructs the deterministic gap. |
| Context encoder | Encodes boundary states, motion differences, mean source context, and duration. |
| Frame encoder | Encodes each analytic gap frame and its temporal code. |
| Feature sum + temporal block | Broadcasts context to gap frames, then applies a residual temporal convolution. |
| Bounded head | Predicts limited geometric/root corrections; the analytic prior also reaches the decoder directly. |
| Target bypass | Keeps the complete native target outside the learned output. |

<p align="center"><b>189,188 trainable parameters · 13-frame history · HumanML3D native 263-D · 20 Hz</b></p>

## Demos

<div align="center"><a href="https://luomingshuang.github.io/AsyncHandoff/#demos"><img src="assets/gallery.jpg" width="900" alt="One recording per provider: frames and phase timeline"></a></div>

Fifteen one-minute recordings — five per provider — on the [project page](https://luomingshuang.github.io/AsyncHandoff/#demos). Each is one persistent 20 Hz player receiving successive instructions: **70/70 complete targets, 0.0 s unserved playback**. The timeline colours show streaming response, learned entry bridge, complete target and history continuation. Each video comes with its native motion record and full provenance.

All videos are rendered after the [output postprocessing](#output-postprocessing) stage (de-jittering + anatomical IK). They are qualitative examples, separate from the frozen benchmark and not a matched provider comparison.

## Quick start

Python 3.10+ is required for the core. Use the Python/CUDA versions recommended by each external generator in separate environments when necessary.

```bash
git clone https://github.com/luomingshuang/Asynchandoff-2026-streaming-t2m.git
cd Asynchandoff-2026-streaming-t2m
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

# Core tests: no generator weights, datasets, or CUDA required.
pytest -q
python tools/check_release.py
```

<details>
<summary><b>Repository layout</b></summary>

```text
asynchandoff/       Readable core and public training/inference/evaluation entrypoints
  postprocess/      Output de-jittering, anatomical IK and floor clearance
reference/          Experiment implementations with traceable research module names
configs/            Frozen recipe and external-path example
checkpoints/        The two selected connector checkpoints + SHA-256 manifest
provenance/         Source correspondence, checkpoint identities, reported observations
docs/               Assets, training, evaluation, postprocessing and reproducibility
project/            Offline copy of the project page (python tools/serve_project.py)
tests/              Numerical equivalence, gradients, input integrity, metric and postprocessing checks
tools/              Asset preflight and release checks
```

Run commands from the repository root after an editable installation. `reference/` is intentionally retained: experiment entrypoints depend on it.
</details>

### External models and assets

| Asset | Official repository | Weights / setup |
| :-- | :-- | :-- |
| FloodDiffusion — streaming backbone | [AlayaLab/FloodDiffusion](https://github.com/AlayaLab/FloodDiffusion) | [Official download bundle](https://huggingface.co/ShandaAI/FloodDiffusionDownloads) · [model card](https://huggingface.co/ShandaAI/FloodDiffusion) |
| MotionGPT3 — non-streaming provider | [OpenMotionLab/MotionGPT3](https://github.com/OpenMotionLab/MotionGPT3) | [Official weights](https://huggingface.co/OpenMotionLab/motiongpt3) |
| MotionHiFlow — non-streaming provider | [ai-lh/MotionHiFlow](https://github.com/ai-lh/MotionHiFlow) | [Official weights](https://huggingface.co/heng-li/MotionHiFlow) · [preparation script](https://github.com/ai-lh/MotionHiFlow/blob/main/prepare.sh) |
| SALAD — non-streaming provider | [seokhyeonhong/salad](https://github.com/seokhyeonhong/salad) | [Official download instructions](https://github.com/seokhyeonhong/salad#-evaluation--pre-trained-weights) |
| HumanML3D | [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) | Follow the dataset's own access and preparation instructions. |
| Text–motion evaluator / GloVe | [EricGuo5513/text-to-motion](https://github.com/EricGuo5513/text-to-motion) | Also linked by FloodDiffusion's official preparation instructions. |
| SMPL-H body model *(optional, mesh rendering)* | [SMPL-X project](https://smpl-x.is.tue.mpg.de/) · [smplx](https://github.com/vchoutas/smplx) | Licensed `SMPLH_NEUTRAL.npz`; see [postprocessing](docs/POSTPROCESSING.md). |

External assets retain their upstream terms. No third-party model binaries or dataset archives are rehosted here. Some upstream weights require accepting access conditions on their original hosting site.

```bash
# Point the variables at assets you have prepared, then check them.
source configs/paths.env.example
python tools/check_assets.py --scope core
python tools/check_assets.py --scope playback
```

The reference FD adapter targets the recorded HumanML3D model/VAE layout, with **10 denoising steps and guidance 5**. It does not automatically substitute a newer upstream model. See [docs/ASSETS.md](docs/ASSETS.md) for the exact layout.

### Connector checkpoints

| Checkpoint | Intended use | Selected update |
| :-- | :-- | --: |
| [Base connector](checkpoints/base_connector.pt) | Entry + history playback | 800 |
| [Jerk-aware connector](checkpoints/jerk_aware_connector.pt) | Entry-output evaluation | 1000 |

Both are approximately 0.73 MiB. Verify [SHA-256 and roles](checkpoints/manifest.json). Run `python tools/install_connectors.py` for the reference-script paths, or pass the file directly to `--checkpoint`. These are the exact selected paper artifacts; no retraining was performed for release. The two checkpoints are **not interchangeable**.

## Inference

> **Output postprocessing is on by default.** Both commands keep their raw native output and additionally export `*.processed.npz` for visualization. Append `--no-postprocess` for native-only output.

### Build a screened entry transition

Inputs are **unnormalized native HumanML3D features**, not SMPL parameters or joint positions:

| Input | Shape | Meaning |
| :-- | :-- | :-- |
| `history.npy` | `[13, 263]` | Motion immediately before the proposed entry boundary. |
| `target.npy` | `[T, 263]`, `T ≥ 3` | The complete adapted target. |
| `connector.pt` | — | A compatible AsyncHandoff state dictionary/checkpoint. |

```bash
python -m asynchandoff.infer \
  --history history.npy \
  --target target.npy \
  --checkpoint checkpoints/base_connector.pt \
  --output runs/example/bridge_and_target.npy
```

The ordered gap search is `[4, 6, 8, 12, 16, 24, 32]`; the first physically admitted candidate is selected. The output is `[bridge; target]`, and target features remain exactly equal to the input target. A JSON sidecar records all attempted lengths and admission checks. If none passes, the command records rejection and does not silently emit an invalid transition. Existing outputs are not overwritten.

### Run entry + history playback

Uses the released queue/player and pure-history runtime, with the official FD backbone and a cached complete target:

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

### Output postprocessing

The project videos are rendered with this stage. It runs **after** a record is generated and never feeds back into generator history, target features, admission checks or reported results.

| Step | Operation |
| :-- | :-- |
| 1 · De-jitter | Savitzky–Golay filter on joint trajectories (window 7, order 2). |
| 2 · Rotations | Twist-resolved local rotations; with SMPL-H, bounded limb fitting (≤ 0.12 rad). |
| 3 · SO(3) smoothing | Two passes of a 7-tap relative-rotation filter. |
| 4 · Anatomy | Neck/ankle cones (0.85/1.05 rad), hinge knees and elbows, neutral head/wrists/fingers. |
| 5 · Leg IK + floor | Two-bone IK toward the source ankles with pelvis-aligned knee poles, then residual floor clearance; vertices are skinned again, never warped. |

```bash
pip install -e '.[mesh]'                                      # optional, for full SMPL-H meshes
export ASYNCHANDOFF_SMPLH_MODEL=/your/licensed/models/SMPLH_NEUTRAL.npz
python -m asynchandoff.postprocess --input runs/existing/playback.npz   # process an existing record
```

Without the body-model asset, the explicitly labelled `skeletal-22` profile exports joints and rotations. Processing time is recorded separately and excluded from model/player timing; the filters use future neighbours, so live use needs a buffered output stage. Profiles, settings and API: [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md).

## Training

Only the connector is optimized; both generators and the metric encoders remain frozen.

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

The original foot-motion penalty indexing is retained for consistency with the recorded jerk-aware experiment. The `c2_window` variant is a diagnostic control, not the reported loss-only model. For capture schemas, initialization dependencies, losses, and safe resumption, read [docs/TRAINING.md](docs/TRAINING.md).

## Evaluation

### Lightweight metric utilities

```bash
# NPZ keys: text and motion, paired [N, D] embeddings in the fixed query order.
python -m asynchandoff.evaluate retrieval --embeddings embeddings.npz --output runs/retrieval.json

# Unnormalized world-space [T, 22, 3] joint positions at 20 Hz.
python -m asynchandoff.evaluate kinematics --joints joints.npy --output runs/kinematics.json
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

| Observation | Result | Setting |
| :-- | :-- | :-- |
| Three-provider **entry output** | **+1.95 / +2.32 / +3.26 pp R@1** (MotionGPT3 / MotionHiFlow / SALAD) over matched streaming | Jerk-aware checkpoint, HumanML3D full test |
| MotionGPT3 **entry + history playback** | **96.93 %** complete target delivery, **+2.27 pp R@1** over the FD reference | Base checkpoint, cached targets, replayed readiness |

Playback interruptions and mixed jerk results remain in the reported evidence. Semantic alignment, complete delivery, frame availability and smoothness are different measurements. These statements describe completed experiments; the code release does not turn them into a fresh rerun or combine their different checkpoints and observation windows. The source result snapshot is in [provenance/reported_comparison.json](provenance/reported_comparison.json).

> **Release status.** Core numerical equivalence and CPU unit tests are verified. Full generator playback and training require external CUDA environments, generated capture data, and connector checkpoints. Checkpoint identities are documented; the two selected connector checkpoints are included under [`checkpoints/`](checkpoints/), while the original full-test caches are not bundled. See [asset availability](docs/ASSETS.md) before starting a long run.

## Reproducibility

| Guide | Covers |
| :-- | :-- |
| [docs/ASSETS.md](docs/ASSETS.md) | Asset locations and availability |
| [docs/TRAINING.md](docs/TRAINING.md) | Training, captures and checkpoint lineage |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluation scopes, denominators and metrics |
| [docs/POSTPROCESSING.md](docs/POSTPROCESSING.md) | Output de-jittering, IK and floor clearance |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Paper-to-code map and release changes |
| [provenance/source_manifest.json](provenance/source_manifest.json) | Source correspondence and checksums |

The public core is tested against the retained connector implementation with identical state dictionaries, including nonzero learned corrections. The resource-admission adapter is portable and does not reproduce the original laboratory GPU scheduling environment. Host timing must therefore be measured and disclosed again on a new machine.

## Acknowledgements

We thank the authors of FloodDiffusion, MotionGPT3, MotionHiFlow, SALAD, HumanML3D, SMPL-H and the text–motion evaluation tools. Please cite their work when using those components. Upstream models and code remain in their official repositories.

## License

Our implementation is released under the [MIT License](LICENSE). External models, datasets, pretrained weights, body models and evaluator assets are governed by their own licenses and access conditions.
