# Crowd Flow & Foot-Traffic Heatmap Analytics (YOLO11x)

Real-time pedestrian detection, per-frame crowd counting, and decaying spatial foot-traffic heatmap generation on 4K indoor surveillance footage using Ultralytics YOLO11x and OpenCV.

## Overview

Understanding pedestrian density and movement bottlenecks in multi-level commercial spaces requires more than static headcounts. This project processes 4K 60 FPS shopping mall atrium footage to detect people in every frame, track occupancy over time, and project each person's ground-plane position onto a temporally decaying heatmap—highlighting high-traffic corridors, store entrances, and escalator bottlenecks.

## Key Features & Methodology

* **Person Detection:** Uses `YOLO11x` (`yolo11x.pt`) filtered exclusively to COCO class `0` (`person`).
* **Ground-Plane Foot Projection:** Maps each bounding box's bottom-center coordinate $\left(\frac{x_1 + x_2}{2},\; y_2\right)$ onto a `float32` accumulation canvas (`BLOB_RADIUS = 40`, `HEAT_INTENSITY = 15`).
* **Temporal Decay:** Applies exponential decay (`DECAY_RATE = 0.98`) on every frame so the heatmap emphasizes active movement trails and recent dwell zones rather than saturating into static noise.
* **Live Video Overlay:** Blends a `COLORMAP_JET` heatmap over the original frame (40% heatmap / 60% video), overlays YOLO bounding boxes, and renders a live `Humans: <count>` counter.
* **Structured Telemetry:** Exports frame-by-frame timestamps and occupancy counts to CSV alongside accumulated heatmap snapshots.

## Repository Structure

```text
crowd-heatmap-yolo11/
├── data/
│   └── .gitkeep                 # Local input videos (excluded from Git)
├── outputs/
│   ├── demo.gif                 # 5-second annotated detection & heatmap preview
│   ├── heatmap_overlay.jpg      # Final heatmap blended onto atrium background
│   ├── final_heatmap2.png       # Run 1 accumulated heatmap
│   ├── final_heatmap2 (1).png   # Run 2 accumulated heatmap
│   ├── final_heatmap2 (2).png   # Run 3 accumulated heatmap
│   └── human_count_log2.csv     # Frame-level occupancy log
├── src/
│   └── heatmap_tracker.py       # Main inference and visualization pipeline
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Prerequisites & Installation

* Python 3.9+
* NVIDIA GPU with CUDA recommended for 4K inference with `yolo11x.pt` (CPU is supported but significantly slower)

```powershell
git clone [https://github.com/RafigHasanli/crowd-heatmap-yolo11.git](https://github.com/RafigHasanli/crowd-heatmap-yolo11.git)
cd crowd-heatmap-yolo11

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Usage

1. Place your input video at `data\input.mp4`.
2. Run the pipeline from the repository root:

```powershell
python src\heatmap_tracker.py
```

`yolo11x.pt` downloads automatically on first run via Ultralytics. Outputs are written to `outputs\`:
* `outputs\output_heatmap.mp4` — Annotated video with bounding boxes, live count, and heatmap overlay.
* `outputs\human_count_log.csv` — Per-frame occupancy log (`frame`, `timestamp`, `human_count`).
* `outputs\final_heatmap.png` — Final accumulated `COLORMAP_JET` heatmap.

## Input & Results Summary

### Input Footage
* **Scene:** Multi-level indoor shopping mall atrium (lower-level storefronts, central walkways, escalators, and upper-level mezzanine)
* **Resolution & Frame Rate:** `3840 × 2160` (4K UHD) at `59.94 FPS`
* **Duration:** `40.31 seconds` (`2,417` frames)

### Occupancy Metrics (`outputs/human_count_log2.csv`)

| Metric | Value |
| :--- | :--- |
| Total Frames Processed | 2,417 |
| Mean Occupancy | 19.09 people / frame |
| Median Occupancy | 19.0 people / frame |
| Standard Deviation | 2.64 |
| Interquartile Range (25% – 75%) | 17 – 21 people |
| Minimum Occupancy | 11 (Frame 956 @ 15.95 s) |
| Peak Occupancy | 27 (Frame 739 @ 12.33 s) |

### Sample Log Output

```csv
frame,timestamp,human_count
0,0.0,21
1,0.02,20
2,0.03,21
3,0.05,21
4,0.07,22
```

### Visual Results

#### Live Detection & Decaying Trail Preview
![Tracking and Heatmap Demo](outputs/demo.gif)

#### Spatial Foot-Traffic Overlay
![Atrium Foot-Traffic Heatmap Overlay](outputs/heatmap_overlay.jpg)

#### Raw Accumulated Heatmap
![Final Foot-Traffic Heatmap](outputs/final_heatmap2%20(2).png)

*Hotspots (red/yellow) correspond to active pedestrian clusters and steady movement corridors across the lower atrium floor, escalator approach, and upper mezzanine railing.*

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.