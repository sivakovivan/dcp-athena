"""Direct linear triangulation for calibrated camera observations."""

import numpy as np


def _triangulate_batch(points_2d, cam_mats_extrinsic):
    """
    Batch-triangulate 2D points from multiple cameras to 3D via DLT + SVD.

    Points are grouped by their camera-visibility bitmask so that all points
    sharing the same set of visible cameras are triangulated in a single
    vectorised SVD call.  All visible cameras contribute equally.

    Parameters:
        points_2d (np.ndarray): Undistorted normalised 2D points,
            shape (ncams, npoints, 2).  NaN where the landmark is missing.
        cam_mats_extrinsic (np.ndarray): Camera extrinsic matrices,
            shape (ncams, 3, 4) or (ncams, 4, 4).

    Returns:
        np.ndarray: Triangulated 3D points, shape (npoints, 3).
            NaN where fewer than 2 cameras observed the point.
    """
    ncams, npoints, _ = points_2d.shape
    data3d = np.empty((npoints, 3))
    data3d[:] = np.nan

    # Build a visibility mask and group points by their camera-visibility pattern
    good_mask = ~np.isnan(points_2d[:, :, 0])  # (ncams, npoints)

    # Encode each point's visibility as a bitmask for fast grouping
    patterns = np.zeros(npoints, dtype=np.int32)
    for cam in range(ncams):
        patterns += good_mask[cam].astype(np.int32) << cam

    # Process each unique visibility pattern as a batch
    for pat in np.unique(patterns):
        ncams_pat = bin(pat).count('1')
        if ncams_pat < 2:
            continue

        active_cams = [c for c in range(ncams) if (pat >> c) & 1]
        point_indices = np.where(patterns == pat)[0]
        npts_batch = len(point_indices)

        mats = cam_mats_extrinsic[active_cams]  # (ncams_pat, 3or4, 4)
        pts = points_2d[active_cams][:, point_indices, :]  # (ncams_pat, npts_batch, 2)

        # Build the constraint matrix A for all points in this batch
        A = np.zeros((npts_batch, ncams_pat * 2, 4))
        for i in range(ncams_pat):
            x = pts[i, :, 0]  # (npts_batch,)
            y = pts[i, :, 1]
            mat = mats[i]     # (3or4, 4) — use first 3 rows
            A[:, 2 * i, :] = x[:, None] * mat[2][None, :] - mat[0][None, :]
            A[:, 2 * i + 1, :] = y[:, None] * mat[2][None, :] - mat[1][None, :]

        # Batch SVD
        _, _, vh = np.linalg.svd(A, full_matrices=True)
        p3d = vh[:, -1, :]
        p3d = p3d[:, :3] / p3d[:, 3:4]

        data3d[point_indices] = p3d

    return data3d
