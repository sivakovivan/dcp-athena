"""Verify the adapters against the installed, published triangulators."""

import cv2
import numpy as np
import pytest

from athena.algorithms import msac, ransac


@pytest.mark.parametrize(("backend", "dependency"), [(ransac, "pycolmap"), (msac, "aniposelib")])
def test_robust_backends_reconstruct_valid_points(backend, dependency):
    pytest.importorskip(dependency)
    ncams = 6
    extrinsics = np.repeat(np.eye(4)[None], ncams, axis=0)
    intrinsics = np.repeat(np.array([[[700., 0., 310.], [0., 630., 235.], [0., 0., 1.]]]), ncams, axis=0)
    for cam, angle in enumerate(np.linspace(0, 2 * np.pi, ncams, endpoint=False)):
        rotation = np.array([0.03 * np.cos(angle), 0.05 * np.sin(angle), 0.02 * cam])
        extrinsics[cam, :3, :3] = cv2.Rodrigues(rotation)[0]
        extrinsics[cam, :3, 3] = [np.cos(angle), np.sin(angle), 0.1 * cam]

    known = np.array([
        [0.4, 0.3, 5.0], [-0.1, 0.4, 4.0], [0.3, 0.2, -4.0],
        [-0.7, 0.1, 4.5], [0.2, -0.4, 5.5],
    ])
    camera_xyz = extrinsics[:, :3, :3] @ known.T + extrinsics[:, :3, 3, None]
    pixel_homogeneous = (intrinsics @ camera_xyz).transpose(0, 2, 1)
    pixels = pixel_homogeneous[..., :2] / pixel_homogeneous[..., 2:]
    pixels[0, 0] += [110.0, -90.0]
    pixels[1, 0] = np.nan
    pixels[2:, 1] = np.nan
    pixels[2, 4] += [130.0, -170.0]
    pixels[3:, 4] = np.nan
    normalized = (pixels - intrinsics[:, None, :2, 2]) / np.diagonal(intrinsics, axis1=1, axis2=2)[:, None, :2]
    sizes = [(640, 480)] * ncams

    result = backend.triangulate(normalized, pixels, extrinsics, intrinsics, image_sizes=sizes)
    np.testing.assert_allclose(result[[0, 3]], known[[0, 3]], atol=1e-7)
    assert np.isnan(result[[1, 2, 4]]).all()

    result = backend.triangulate(
        normalized[:2, 3:4], pixels[:2, 3:4], extrinsics[:2], intrinsics[:2], image_sizes=sizes[:2],
    )
    np.testing.assert_allclose(result, known[3:4], atol=1e-7)
