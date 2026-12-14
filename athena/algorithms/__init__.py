"""Landmark triangulation backends for the ATHENA pipeline."""

from . import msac, ransac, stock


DEFAULT_TRIANGULATION_METHOD = "stock"

# Each backend receives normalized observations, undistorted pixel observations,
# world-to-camera extrinsics, and intrinsics. The observation arrays are ordered
# (camera, point, xy), with NaN for missing detections. Backends return
# (point, xyz) in the calibration coordinate system. The robust backends also
# receive image_sizes in camera order as (width, height) pairs.
TRIANGULATORS = {
    "stock": stock.triangulate,
    "ransac": ransac.triangulate,
    "msac": msac.triangulate,
}

TRIANGULATION_LABELS = {
    "stock": "Stock",
    "ransac": "LO-RANSAC",
    "msac": "MSAC",
}
