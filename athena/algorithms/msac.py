"""Triangulate landmarks with the published Anipose PyTorch MSAC estimator."""

import numpy as np

from .shared.consensus import PIXEL_THRESHOLD, minimum_views


def triangulate(_points_2d_normalized, points_2d_px, extrinsics, intrinsics, *, image_sizes):
    """Pass all landmarks to Anipose's batched camera-pair MSAC solver."""
    try:
        from aniposelib import Camera, CameraGroup
        from torch import no_grad
    except ImportError as error:
        raise ImportError("MSAC requires the dcp-athena [msac] extra (aniposelib-pytorch).") from error
    import cv2

    ncams, npoints, _ = points_2d_px.shape
    required = minimum_views(ncams)
    if ncams < required or not npoints:
        return np.full((npoints, 3), np.nan)

    # Convert ATHENA's world-to-camera rotation matrix to Anipose's Rodrigues
    # vector. Use zero distortion because detection already used rectified images.
    cameras = CameraGroup([
        Camera(
            matrix=K, dist=np.zeros(5), size=size,
            rvec=cv2.Rodrigues(pose[:3, :3])[0].ravel(), tvec=pose[:3, 3],
            name=f"cam{index}",
        )
        for index, (pose, K, size) in enumerate(zip(extrinsics, intrinsics, image_sizes, strict=True))
    ])
    visible = np.isfinite(points_2d_px).all(axis=-1)
    pixels = np.where(visible[..., None], points_2d_px, np.nan)
    with no_grad():
        # Anipose owns pair generation, capped squared pixel scoring, and
        # refinement. Keep finite off-image detections eligible as in ATHENA.
        result = cameras.triangulate_robust(
            pixels, method="msac", tau=PIXEL_THRESHOLD, min_inliers=required,
            mask_out_of_bounds=False, check_invertible=False,
        )

    # Anipose may report a view used in the refit even if refinement moved its
    # residual beyond tau. Count views that still satisfy the cutoff and depth.
    xyz = np.array(result.p3d, copy=True)
    depth = extrinsics[:, 2, :3] @ xyz.T + extrinsics[:, 2, 3, None]
    supported = result.inliers & visible & (result.errors <= PIXEL_THRESHOLD) & (depth > 0)
    xyz[supported.sum(axis=0) < required] = np.nan
    return xyz
