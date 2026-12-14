"""Landmark triangulation backends for the ATHENA pipeline."""

from . import stock


DEFAULT_TRIANGULATION_METHOD = "stock"

# Each backend receives normalized observations, undistorted pixel observations,
# world-to-camera extrinsics, and intrinsics. The observation arrays are ordered
# (camera, point, xy), with NaN for missing detections. Backends return
# (point, xyz) in the calibration coordinate system.
TRIANGULATORS = {
    "stock": stock.triangulate,
}
