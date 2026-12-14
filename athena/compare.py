"""Compare raw hand triangulation on one set of saved ATHENA detections."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from athena.algorithms import DEFAULT_TRIANGULATION_METHOD, TRIANGULATION_LABELS, TRIANGULATORS
from athena.algorithms.shared.reprojection import _batch_reproject
from athena.triangulaterefine import (
    _camera_image_sizes,
    _camera_landmark_dirs,
    _load_body_and_hands,
    _load_camera_calibration,
    _recording_videos,
    _switch_hands,
    _triangulation_coordinates,
)


HAND_LANDMARKS = slice(33, 75)  # Right hand, then left hand.


def _summarize(results, seconds, pixels, intrinsics, extrinsics):
    valid = {method: np.isfinite(points).all(axis=1) for method, points in results.items()}
    common_points = np.logical_and.reduce(list(valid.values()))
    common_pixels = pixels[:, common_points]
    errors = {
        method: np.linalg.norm(
            _batch_reproject(points[common_points], intrinsics, extrinsics) - common_pixels, axis=-1,
        )
        for method, points in results.items()
    }
    # Score identical camera observations, including views the backend may have rejected.
    common_views = np.logical_and.reduce([np.isfinite(error) for error in errors.values()])
    shared_count = int(common_views.sum())
    return [
        {
            'method': method,
            'reconstructed': int(valid[method].sum()),
            'total': len(valid[method]),
            'coverage_pct': float(100 * valid[method].mean()),
            'shared_3d_points': int(common_points.sum()),
            'shared_2d_observations': shared_count,
            'median_reprojection_px': float(np.median(errors[method][common_views])) if shared_count else None,
            'p90_reprojection_px': float(np.percentile(errors[method][common_views], 90)) if shared_count else None,
            'backend_seconds': seconds[method],
        }
        for method in results
    ]


def _print_summary(summary):
    first = summary[0]
    print(f"Shared landmarks: {first['shared_3d_points']:,} | Shared 2D observations: {first['shared_2d_observations']:,}")
    print(f"{'Method':<12} {'Reconstructed':>16} {'Coverage':>9} {'Median px':>11} {'P90 px':>9} {'Seconds':>9}")
    for row in summary:
        count = f"{row['reconstructed']}/{row['total']}"
        median, p90 = row['median_reprojection_px'], row['p90_reprojection_px']
        median_text = 'n/a' if median is None else f'{median:.2f}'
        p90_text = 'n/a' if p90 is None else f'{p90:.2f}'
        print(
            f"{TRIANGULATION_LABELS[row['method']]:<12} {count:>16} {row['coverage_pct']:>8.1f}% "
            f"{median_text:>11} {p90_text:>9} {row['backend_seconds']:>9.2f}"
        )
    print("Reprojection is measured on the input detections shared by all methods.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='ATHENA session folder')
    parser.add_argument('recording', help='Recording folder name within the session')
    parser.add_argument('--output', type=Path, help='New directory for summary.csv and raw 3D hand arrays')
    args = parser.parse_args(argv)
    if Path(args.recording).name != args.recording or args.recording in ('.', '..'):
        parser.error("Pass the recording folder name, without its parent path.")
    if args.output is not None and args.output.exists():
        parser.error(f"Output path already exists: {args.output}")

    try:
        extrinsics, intrinsics, _, _ = _load_camera_calibration(args.session)
        ncams = len(extrinsics)
        if ncams < 2:
            raise ValueError("Comparison requires at least two calibrated cameras.")
        sizes = _camera_image_sizes(_recording_videos(args.session, args.recording), ncams, args.recording)
        trial = args.session / 'landmarks' / args.recording
        landmarks = _load_body_and_hands(_camera_landmark_dirs(trial, ncams, numbered=True))
        _, nframes, nlandmarks, _ = landmarks.shape
        if not nframes or nlandmarks != HAND_LANDMARKS.stop:
            raise ValueError("Expected nonempty saved detections with 33 body and 42 hand landmarks.")
        corrected = _switch_hands(landmarks, ncams, nframes, nlandmarks, intrinsics, extrinsics)
        normalized, pixels = _triangulation_coordinates(corrected[:, :, HAND_LANDMARKS], intrinsics)

        results, seconds = {}, {}
        for method, triangulate in TRIANGULATORS.items():
            print(f"Running {TRIANGULATION_LABELS[method]}...", file=sys.stderr, flush=True)
            options = {} if method == DEFAULT_TRIANGULATION_METHOD else {'image_sizes': sizes}
            started = perf_counter()
            results[method] = triangulate(normalized, pixels, extrinsics, intrinsics, **options)
            seconds[method] = perf_counter() - started
        summary = _summarize(results, seconds, pixels, intrinsics, extrinsics)

        if args.output is not None:
            args.output.mkdir(parents=True)
            with (args.output / 'summary.csv').open('w', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
            for method, points in results.items():
                np.save(args.output / f'{method}_hands_3d.npy', points.reshape(nframes, -1, 3))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))

    _print_summary(summary)


if __name__ == '__main__':
    main()
