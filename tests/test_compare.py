"""Check that comparison scores use a shared set of observations."""

import numpy as np

from athena.compare import _summarize


def test_reprojection_scores_use_only_points_reconstructed_by_every_method():
    intrinsics = [np.eye(3), np.eye(3)]
    extrinsics = np.repeat(np.eye(4)[None], 2, axis=0)
    pixels = np.array([[[0., 0.], [40., 40.]], [[np.nan, np.nan], [50., 50.]]])
    results = {
        'stock': np.array([[1., 0., 1.], [0., 0., 1.]]),
        'ransac': np.array([[2., 0., 1.], [np.nan, np.nan, np.nan]]),
        'msac': np.array([[3., 0., 1.], [np.nan, np.nan, np.nan]]),
    }

    rows = _summarize(results, dict.fromkeys(results, 0.0), pixels, intrinsics, extrinsics)

    assert [row['coverage_pct'] for row in rows] == [100.0, 50.0, 50.0]
    assert [row['median_reprojection_px'] for row in rows] == [1.0, 2.0, 3.0]
    assert all(row['shared_2d_observations'] == 1 for row in rows)

    results['msac'][:] = np.nan
    rows = _summarize(results, dict.fromkeys(results, 0.0), pixels, intrinsics, extrinsics)
    assert all(row['median_reprojection_px'] is None for row in rows)
