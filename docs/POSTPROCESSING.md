# Motion output postprocessing

The released inference and playback **commands enable output postprocessing by
default**. It is independent of connector training, target admission, and the
frozen evaluation code. Use the `preferred_motion_output` in the command's JSON
report for visualization or motion export.

## Outputs and profiles

| File | Contents |
| :-- | :-- |
| Original `.npy` / `.npz` | Native features and original execution record; never rewritten by postprocessing. |
| `*.processed.npz` | Processed 22-joint motion, local rotation matrices, original timestamps, and floor clearance. SMPL-H mode additionally includes vertices and faces. Ownership and phase labels are copied when available. |
| `*.processed.json` | Applied stages, actual profile, settings, fitting errors, processing time, and hashes of raw input, implementation, and optional SMPL-H asset. |

Two explicit profiles are available:

- **`skeletal-22`**: default without a body-model asset. Estimates fixed bone
  lengths from the clip, reconstructs a HumanML3D-axis skeleton, and applies
  filtering, anatomical constraints, leg IK and joint-floor clearance. This
  produces joints and rotations, **not a fitted body mesh**.
- **`reviewed-v6-smplh`**: selected when `--smplh-model` or
  `ASYNCHANDOFF_SMPLH_MODEL` points to a licensed neutral SMPL-H NPZ. Ports the
  reconstruction used for the fifteen project videos, including bounded limb
  fitting and skinned-surface floor clearance. It needs the optional `mesh`
  dependencies and the external model file. An invalid requested asset fails
  explicitly rather than silently selecting another profile.

## Enable the full video reconstruction once

```bash
pip install -e '.[mesh]'
export ASYNCHANDOFF_SMPLH_MODEL=/your/licensed/models/SMPLH_NEUTRAL.npz

# Both existing commands now export the processed motion automatically.
python -m asynchandoff.infer \
  --history history.npy --target target.npy \
  --checkpoint checkpoints/base_connector.pt \
  --output runs/new/bridge_and_target.npy

python -m asynchandoff.playback \
  --target target.npy --text "Jump forward once." \
  --checkpoint checkpoints/base_connector.pt \
  --output runs/new/playback.npz
```

The reconstruction device defaults to **CPU**, independently of the generator.
For a device you have reserved, specify `--postprocess-device cuda:1`. This
module does not choose GPUs, launch background workers, or stop other processes.
For this project's current server, GPUs 0 and 2 are reserved and must not be
selected. SMPL-H fitting can be substantially slower on CPU.

To process an existing record without regenerating any motion:

```bash
python -m asynchandoff.postprocess --input runs/existing/playback.npz
# Accepts native [T,263] NPY, [T,22,3] joint NPY, or NPZ with joints/features.
```

To retain the original native-only command behavior, append
`--no-postprocess`. The low-level `infer.build()` API deliberately continues to
return native features; direct API consumers can call `process_motion()` on
reconstructed joints explicitly:

```python
from asynchandoff.postprocess import PostprocessConfig, process_motion

processed, report = process_motion(
    joints,  # finite [T,22,3], metres, Y-up, HumanML3D joint order
    PostprocessConfig(smplh_model="/your/SMPLH_NEUTRAL.npz", device="cpu"),
    timestamps=clock,
)
```

## Computation

1. Filter source joint trajectories with a seven-frame, order-two
   Savitzky–Golay filter. Short clips use a smaller odd window or a copy.
2. Recover twist-resolved local rotations using pelvis/chest frames, limb
   directions and stable bend axes. With SMPL-H, fit bounded limb corrections
   (at most 0.12 rad; 80 Adam iterations by default).
3. Apply two passes of relative-rotation smoothing on SO(3), with weights
   `[.05, .10, .20, .30, .20, .10, .05]`. Vertices are skinned again from the
   rotations; they are not averaged or warped.
4. Bound local neck and ankle rotations (cones of 0.85 and 1.05 rad), constrain
   elbow bending, and leave head/wrist/finger offsets neutral.
5. Solve each two-link leg toward its filtered source ankle, using a
   pelvis-aligned knee pole and strictly one-axis knee bending `[0,2.65]` rad.
   Recompute geometry for four clearance passes, then apply residual vertical
   root clearance to keep the reconstructed surface/joints above the floor.

The neutral distal pose avoids fitting unstable twist from sparse 22-joint
observations; it does not recover detailed finger articulation. The floor stage
reduces penetration but is not a foot-locking or full-body physics solver.

## Scope and timing

Processing changes the **output reconstruction**. The raw target's native
features, frame count/order and player timestamps remain intact. Processed
joint coordinates and rotations are not claimed to be identical to the raw
target. They never feed back into the frozen generator's history or admission
checks. No processed 263-D feature stream is fabricated.

These filters use future neighbours and operate **after a clip/record is
generated**. The default commands export processed results before returning;
they do not claim zero-lookahead, per-frame online smoothing. Processing time
is recorded separately and excluded from the original player/model timing.
Live use needs an explicitly buffered output stage and a new latency evaluation.

The code supports the project visualizations. It does not change any frozen
paper result and does not guarantee collision-free motion, perfect contact,
semantic correctness, or elimination of every possible artifact.

## Checks

`tests/test_postprocess.py` checks short clips, raw/timestamp preservation,
fixed bone lengths, proper rotations, neck/ankle limits, pure knee hinges,
floor clearance, rotational wrap-around, degenerate frame axes, jitter
reduction, default export, explicit disable, and non-overwrite behavior.
SMPL-H mesh reconstruction additionally requires the licensed external asset;
the asset-free tests do not substitute for testing that installation.

SMPL-H/SMPL-X code and body models retain their upstream licenses. See
[the official project](https://smpl-x.is.tue.mpg.de/) and
[smplx](https://github.com/vchoutas/smplx). No body-model weights are bundled.
