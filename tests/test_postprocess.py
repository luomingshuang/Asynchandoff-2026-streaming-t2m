"""Output reconstruction must preserve raw data, valid anatomy and time."""

import argparse
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from asynchandoff.postprocess import process_motion, PostprocessConfig
from asynchandoff.postprocess.pipeline import SkeletonRig
from asynchandoff.postprocess.kinematics import PARENTS, basis, frame
from asynchandoff.postprocess.filters import smooth_rotations
from asynchandoff.postprocess.io import add_arguments, export_processed, output_paths


def sample_motion(count=41):
    offsets = np.array(
        [
            [0, 0, 0],
            [0.1, 0, 0],
            [-0.1, 0, 0],
            [0, 0.12, 0],
            [0, -0.4, 0],
            [0, -0.4, 0],
            [0, 0.12, 0],
            [0, -0.4, 0],
            [0, -0.4, 0],
            [0, 0.12, 0],
            [0, 0, 0.14],
            [0, 0, 0.14],
            [0, 0.1, 0],
            [0.1, 0, 0],
            [-0.1, 0, 0],
            [0, 0.14, 0],
            [0.1, 0, 0],
            [-0.1, 0, 0],
            [0.25, 0, 0],
            [-0.25, 0, 0],
            [0.23, 0, 0],
            [-0.23, 0, 0],
        ]
    )
    rest = np.zeros((22, 3))
    for q in range(1, 22):
        rest[q] = rest[PARENTS[q]] + offsets[q]
    source = np.broadcast_to(rest, (count, 22, 3)).copy()
    source[:, :, 1] += 0.82
    source[:, :, 0] += (np.arange(count) * 0.025 + 0.008 * (-1.0) ** np.arange(count))[
        :, None
    ]
    return source


@pytest.mark.parametrize("count", [1, 2, 3, 41])
def test_shapes_timing_rig_and_bounds(count):
    source = sample_motion(count)
    original = source.copy()
    clock = np.arange(count) * 0.051
    data, report = process_motion(source, timestamps=clock)
    assert np.array_equal(source, original)
    assert np.array_equal(data["clock"], clock)
    assert np.isfinite(data["joints"]).all()
    assert data["joints"].shape == source.shape
    assert data["joints"][:, :, 1].min() >= 0
    rotations = data["rotations"]
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-5)
    assert (
        Rotation.from_matrix(rotations[:, 12].astype(float)).magnitude().max()
        <= 0.85001
    )
    for q in [7, 8]:
        assert (
            Rotation.from_matrix(rotations[:, q].astype(float)).magnitude().max()
            <= 1.05001
        )
    for q in [4, 5]:
        np.testing.assert_allclose(
            Rotation.from_matrix(rotations[:, q].astype(float)).as_rotvec()[:, 1:],
            0,
            atol=1e-6,
        )
    for q in range(1, 22):
        length = np.linalg.norm(
            data["joints"][:, q] - data["joints"][:, PARENTS[q]], axis=-1
        )
        assert np.ptp(length) < 1e-5
    assert report["profile"] == "skeletal-22"


def test_high_frequency_root_noise_reduced_without_changing_length():
    source = sample_motion()
    data, _ = process_motion(source)
    raw = np.diff(source[:, 0, 0], n=2)
    filtered = np.diff(data["joints"][:, 0, 0], n=2)
    assert np.linalg.norm(filtered) < 0.4 * np.linalg.norm(raw)
    assert len(data["joints"]) == len(source)


def test_rotational_wrap_and_degenerate_basis():
    matrices = Rotation.from_euler(
        "y", np.array([179, -179, 179, -179, 179])[:, None], degrees=True
    ).as_matrix()[:, None]
    filtered = smooth_rotations(matrices)
    assert np.rad2deg(Rotation.from_matrix(filtered[:, 0]).magnitude()).min() > 170
    for m in [
        basis(np.array([1.0, 0, 0]), np.array([1.0, 0, 0])),
        frame(np.array([0.0, 1, 0]), np.array([0.0, 1, 0])),
    ]:
        np.testing.assert_allclose(m.T @ m, np.eye(3), atol=1e-7)
        assert np.linalg.det(m) > 0


def test_default_export_and_explicit_disable(tmp_path):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args([])
    path = tmp_path / "raw.npz"
    source = sample_motion(5)
    np.savez(path, joints=source)
    raw_bytes = path.read_bytes()
    result = export_processed(path, {"joints": source}, args)
    assert result["enabled"]
    assert path.read_bytes() == raw_bytes
    processed, report = output_paths(path)
    assert processed.exists()
    assert json.loads(report.read_text())["native_features_modified"] is False
    with pytest.raises(FileExistsError):
        export_processed(path, {"joints": source}, args)
    args.no_postprocess = True
    assert export_processed(path, {}, args)["preferred_motion_output"] == str(path)


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        process_motion(np.zeros((0, 22, 3)))
    source = sample_motion(3)
    source[1, 2, 0] = np.nan
    with pytest.raises(ValueError):
        process_motion(source)
    with pytest.raises(ValueError):
        process_motion(sample_motion(3), timestamps=[0, 2, 1])
