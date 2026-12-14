# dcp-athena

An [ATHENA](https://github.com/neural-control-and-computation-lab/athena) fork for adapting the ATHENA tracking software for reconstructing DCPiano hand landmarks from synchronized camera recordings and camera calibrations. [Stock ATHENA](athena/algorithms/stock.py) is the default triangulator.

## Run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.12 with Tkinter. Launch Stock ATHENA from this checkout:

```sh
uv run --locked athena
```

For 2D extraction, put `hand_landmarker.task` and `pose_landmarker_full.task` in `athena/models/`. [Hand model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker#models) · [Pose model](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models)

To launch with both optional triangulators:

```sh
uv run --locked --extra ransac --extra msac athena
```

Choose **LO-RANSAC** (PyCOLMAP 3.13.0) or **MSAC** (Anipose PyTorch 1.1.0) in **Triangulation and Refinement**. Before smoothing, both use an 8 px cutoff and require three agreeing cameras, or two on a two-camera rig.

1. Open a session folder containing `videos/<recording>/` and `calibration/`. Use one synchronized video per camera and matching JARVIS YAML files or an Anipose TOML. See [sampledata/](sampledata/).
2. Run **2D Extraction** once. For subsequent runs on the same detections, turn it off and run **Triangulation and Refinement**.
3. Find the 3D landmarks and refined 2D reprojections in `landmarks/<recording>/`. LO-RANSAC and MSAC add `_ransac` or `_msac` after the recording name and append the same suffix to the overlay directories.

## Compare triangulators

After 2D extraction, run all three triangulators on the same saved hand detections:

```sh
uv run --locked --extra ransac --extra msac athena-compare path/to/session recording
```

Keep the original camera videos in the session so the CLI can read their dimensions. The table shows hand landmark coverage before smoothing, backend runtime, and median and 90th-percentile reprojection error on the same input observations for all three methods. Reprojection here measures fit to the saved detections. Add `--output path/to/new-comparison` to save `summary.csv` and raw XYZ arrays ordered as frames × 42 hand landmarks (right, then left) × 3.
