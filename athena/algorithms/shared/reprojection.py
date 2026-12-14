"""Pinhole reprojection into undistorted pixel coordinates."""

import numpy as np


def _batch_reproject(points_3d, cam_mats_intrinsic, cam_mats_extrinsic):
    """
    Project 3D points back to 2D pixel coordinates for every camera (vectorized).

    Parameters:
        points_3d (np.ndarray): Shape (npoints, 3).
        cam_mats_intrinsic (list or np.ndarray): Per-camera intrinsic matrices, each (3, 3).
        cam_mats_extrinsic (np.ndarray): Shape (ncams, 3or4, 4).

    Returns:
        np.ndarray: Projected 2D pixel coordinates, shape (ncams, npoints, 2).
            NaN where the input 3D point is NaN.
    """
    ncams = len(cam_mats_intrinsic)
    npoints = points_3d.shape[0]
    result = np.full((ncams, npoints, 2), np.nan)

    # Identify valid (non-NaN) 3D points
    valid = ~np.isnan(points_3d[:, 0])
    if not np.any(valid):
        return result

    pts_valid = points_3d[valid]                                     # (N, 3)
    pts_h = np.hstack([pts_valid, np.ones((pts_valid.shape[0], 1))]) # (N, 4)

    for cam in range(ncams):
        E = cam_mats_extrinsic[cam][:3]          # (3, 4)
        K = np.asarray(cam_mats_intrinsic[cam])   # (3, 3)
        proj = K @ E                               # (3, 4)
        img_h = (proj @ pts_h.T)                   # (3, N)
        # Guard against divide-by-zero (points at or behind camera plane)
        z = img_h[2:3]
        z[z == 0] = 1e-12
        uv = img_h[:2] / z                        # (2, N)
        result[cam, valid, :] = uv.T

    return result
