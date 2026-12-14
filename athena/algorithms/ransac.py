"""Triangulate landmarks with PyCOLMAP's published LO-RANSAC estimator."""

import numpy as np

from .shared.consensus import PIXEL_THRESHOLD, minimum_views


def triangulate(_points_2d_normalized, points_2d_px, extrinsics, intrinsics, *, image_sizes):
    """Pass one landmark's visible views at a time to PyCOLMAP."""
    try:
        import pycolmap
    except ModuleNotFoundError as error:
        if error.name != "pycolmap":
            raise
        raise ImportError("LO-RANSAC requires the dcp-athena [ransac] extra.") from error

    ncams, npoints, _ = points_2d_px.shape
    required = minimum_views(ncams)
    points_3d = np.full((npoints, 3), np.nan)
    if ncams < required or not npoints:
        return points_3d

    # ATHENA detects on undistorted frames. A PINHOLE camera preserves their
    # pixel coordinates while PyCOLMAP constructs the rays from K internally.
    cameras = [
        pycolmap.Camera(
            model="PINHOLE", width=width, height=height,
            params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        )
        for K, (width, height) in zip(intrinsics, image_sizes, strict=True)
    ]
    poses = [pycolmap.Rigid3d(extrinsic[:3, :4]) for extrinsic in extrinsics]
    options = pycolmap.EstimateTriangulationOptions()
    # PyCOLMAP defaults to angular residuals. Here max_error is in pixels.
    options.residual_type = pycolmap.TriangulationResidualType.REPROJECTION_ERROR
    options.ransac.max_error = PIXEL_THRESHOLD
    options.ransac.random_seed = 0

    visible = np.isfinite(points_2d_px).all(axis=-1)
    for point in np.flatnonzero(visible.sum(axis=0) >= required):
        views = np.flatnonzero(visible[:, point])
        result = pycolmap.estimate_triangulation(
            points_2d_px[views, point], [poses[cam] for cam in views],
            [cameras[cam] for cam in views], options,
        )
        if result is None:
            continue
        # The result mask is indexed relative to the submitted views. Apply
        # the absolute support floor after COLMAP's local optimization.
        xyz = result["xyz"]
        inlier_views = views[np.asarray(result["inliers"], dtype=bool)]
        depth = extrinsics[inlier_views, 2, :3] @ xyz + extrinsics[inlier_views, 2, 3]
        if np.isfinite(xyz).all() and np.count_nonzero(depth > 0) >= required:
            points_3d[point] = xyz
    return points_3d
