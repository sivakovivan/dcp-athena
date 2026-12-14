"""Stock ATHENA triangulation and iterative worst-view rejection."""

import numpy as np

from .shared.dlt import _triangulate_batch
from .shared.reprojection import _batch_reproject


def _triangulate_with_filtering(points_2d_undist, points_2d_px,
                                cam_mats_extrinsic, cam_mats_intrinsic,
                                reproj_threshold=15.0, min_cams=2,
                                max_iterations=3):
    """
    DLT triangulation with iterative reprojection-error camera filtering.

    For each point the algorithm:
      1. Triangulates using all visible cameras (equal-weight DLT).
      2. Reprojects the 3D result back to every camera's pixel space.
      3. If the worst camera's reprojection error exceeds *reproj_threshold* and
         more than *min_cams* cameras remain, that camera is masked out and the
         point is re-triangulated.
      4. Steps 2–3 repeat for up to *max_iterations*.

    Parameters:
        points_2d_undist (np.ndarray): Undistorted normalised 2D coords, (ncams, npoints, 2).
        points_2d_px (np.ndarray): Original pixel 2D coords, (ncams, npoints, 2).
            Used for reprojection error computation.  NaN where missing.
        cam_mats_extrinsic (np.ndarray): (ncams, 3or4, 4).
        cam_mats_intrinsic (list): Per-camera (3, 3) intrinsic matrices.
        reproj_threshold (float): Pixel-space error threshold to reject a camera.
        min_cams (int): Never reduce below this many cameras per point.
        max_iterations (int): Maximum filtering passes.

    Returns:
        np.ndarray: Triangulated 3D points, shape (npoints, 3).
    """
    ncams, npoints, _ = points_2d_undist.shape

    # Working copy — we will NaN-out rejected cameras per point
    undist_work = points_2d_undist.copy()

    # Initial triangulation
    data3d = _triangulate_batch(undist_work, cam_mats_extrinsic)

    for _iteration in range(max_iterations):
        # Reproject to pixel space
        reproj = _batch_reproject(data3d, cam_mats_intrinsic, cam_mats_extrinsic)  # (ncams, npoints, 2)

        # Compute per-camera per-point Euclidean error against original pixel coords
        err = np.sqrt(np.nansum((reproj - points_2d_px) ** 2, axis=2))  # (ncams, npoints)

        # Determine which cameras are still active (not NaN) per point
        active = ~np.isnan(undist_work[:, :, 0])  # (ncams, npoints)
        n_active = active.astype(int).sum(axis=0)  # (npoints,)

        # For each point find the worst camera
        err_masked = err.copy()
        err_masked[~active] = -1  # ignore inactive cameras
        worst_cam = np.argmax(err_masked, axis=0)  # (npoints,)
        worst_err = err_masked[worst_cam, np.arange(npoints)]

        # Points to update: worst error exceeds threshold AND we can still drop a camera
        needs_update = (worst_err > reproj_threshold) & (n_active > min_cams) & ~np.isnan(data3d[:, 0])

        if not np.any(needs_update):
            break

        # Mask out the worst camera for each affected point
        update_indices = np.where(needs_update)[0]
        for idx in update_indices:
            cam_to_remove = worst_cam[idx]
            undist_work[cam_to_remove, idx, :] = np.nan

        # Re-triangulate affected points
        data3d = _triangulate_batch(undist_work, cam_mats_extrinsic)

    return data3d


def triangulate(points_2d_normalized, points_2d_px, extrinsics, intrinsics):
    """Run stock ATHENA with the final landmark fit's original settings."""
    return _triangulate_with_filtering(
        points_2d_normalized, points_2d_px, extrinsics, intrinsics,
        reproj_threshold=30.0, min_cams=2,
    )
