"""Common acceptance settings for the robust triangulation backends."""

PIXEL_THRESHOLD = 8.0


def minimum_views(camera_count):
    """Allow two-view reconstruction on a two-camera rig."""
    return 2 if camera_count == 2 else 3
