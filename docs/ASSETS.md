# External assets and local layout

The package does not download weights or accept upstream access terms automatically. Obtain them from the official links in the root README.

## What is included

- The complete connector calculation and training/inference/evaluation source.
- The actual player, reservation policy and pure-history executor.
- A 13-frame generated training initializer used by the retained scripts.
- Source correspondence, frozen checkpoint hashes and compact result/protocol metadata.

## What must be provided separately

1. The official FloodDiffusion source and its Python/CUDA dependencies.
2. FD HumanML3D model, VAE, T5 encoder/tokenizer and metric assets.
3. HumanML3D processed features, text tokens, normalization and official split files.
4. Generated train/validation source caches and captured boundaries.
5. Matching normalization statistics for domain initialization, and selected connector checkpoints or trained replacements.
6. For exact full-test replay: original query plans, cached targets/readiness, FD fallback samples and reference embeddings.

The two selected trained AsyncHandoff checkpoints are included under `checkpoints/` with verified hashes. Generated capture caches and original full-test caches are **not included in this source release**. Third-party pretrained weights alone do not reconstruct these artifacts. Source hashes and schemas document the dependency instead of implying that a download link exists.

## Environment variables

| Variable | Default | Content |
| --- | --- | --- |
| `FLOODDIFFUSION_ROOT` | `external/FloodDiffusion` | Upstream source checkout |
| `FD_OUTPUTS_ROOT` | `checkpoints/flooddiffusion` | FD model and VAE checkpoints |
| `T2M_DEPS_ROOT` | `assets/deps` | T5, GloVe, official evaluator assets |
| `HUMANML_DATA_ROOT` | `data` | Parent of `HumanML3D/` |
| `ASYNCHANDOFF_WORKSPACE` | `reference` | Research cache/output tree used by reference scripts |

Keep the reference source checkout in place. If changing the workspace, its research module paths needed by the traceable helper must also exist; otherwise keep the default and symlink only the required data/cache folders.

Expected FD filenames:

```text
$FD_OUTPUTS_ROOT/
  20251106_063218_ldf/step_step=50000.ckpt
  vae_1d_z4_step=300000.ckpt
$T2M_DEPS_ROOT/
  t5_umt5-xxl-enc-bf16/
    models_t5_umt5-xxl-enc-bf16.pth
    google/umt5-xxl/
  t2m/
  glove/
$HUMANML_DATA_ROOT/HumanML3D/
  train.txt, val.txt, test.txt
  Mean.npy, Std.npy
  new_joint_vecs/
  texts/
```

The adapter loads the recorded model classes from the external source. A newer FD repository revision may change APIs; use the compatible upstream revision and record it. The public release's core tests do not validate a particular external generator environment.

## Native feature contract

The connector expects finite float32 arrays at 20 Hz, with shape `[T,263]`. Channels are root angular velocity (1), planar root velocity (2), root height (1), local joint positions (63), 6-D rotations (126), local velocities (66), foot contacts (4). Values supplied to the connector are **unnormalized**. Mean/std buffers perform internal normalization.

Converting a provider's output into this contract happens before preservation is asserted. Do not flatten `[T,22,3]` joints and call them native features; positions alone do not supply the remaining channels. Use a provider's native-feature decoder or its supported HumanML conversion, with matching root, rotation and contact conventions.
