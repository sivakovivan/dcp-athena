# dcp-athena

An [ATHENA](https://github.com/neural-control-and-computation-lab/athena) fork for adapting the ATHENA tracking software for reconstructing DCPiano hand landmarks from synchronized camera recordings and camera calibrations. [Stock ATHENA](athena/algorithms/stock.py) is the default triangulator.

## Run

Use Python 3.12 with Tkinter. From this checkout, run:

```sh
python -m pip install -e .
athena
```

For 2D extraction, put `hand_landmarker.task` and `pose_landmarker_full.task` in `athena/models/`. [Hand model](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker#models) · [Pose model](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker#models)

1. Open a session folder containing `videos/<recording>/` and `calibration/`. Use one synchronized video per camera and matching JARVIS YAML files or an Anipose TOML. See [sampledata/](sampledata/).
2. Run **2D Extraction** once. For subsequent runs on the same detections, turn it off and run **Triangulation and Refinement**.
3. Find the 3D landmarks and refined 2D reprojections in `landmarks/<recording>/`.
