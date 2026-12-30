# Plastic Bottle Detector Starter

A configurable Ultralytics YOLO project for fine-tuning a detector with one
foreground class. The included public starter data is labeled
`plastic_bottle`, not PET specifically: its source taxonomy does not identify
the resin material. Do not treat this starter model as a PET-only detector.
Training, validation, and inference are available from one command-line tool.

## 1. Install

Use Python 3.10 or newer. From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

For GPU training, install the PyTorch build appropriate for your CUDA version
before installing this project. CPU training works but is substantially slower.

## 2. Create the starter dataset

The starter subset uses TACO (Trash Annotations in Context), whose dataset
Zenodo record is licensed CC BY 4.0. The preparation script downloads only images
with TACO's `Clear plastic bottle` or `Other plastic bottle` annotations, plus
glass-bottle-only images as hard negatives, and converts their boxes to YOLO
format. It resizes images to 640 pixels on the longest side and merges both
plastic-bottle categories into one class. Source URLs, source image-license
notes, and split/category metadata are recorded in
`data/pet_bottles/source/manifest.csv`; source annotations and attribution are
kept under `data/pet_bottles/source/`.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_taco.py
```

This is a small litter-in-context starter dataset, not a representative
commercial PET dataset. TACO distinguishes plastic from glass bottles, but
does not verify that plastic bottles are made of PET. To meet the PET-only
goal, replace/add images with verified PET bottles and annotate them; add
visually similar non-PET bottles and other objects as negative examples.

The resulting YOLO layout is:

```text
data/pet_bottles/
  data.yaml
  source/
    annotations.json
    manifest.csv
    ATTRIBUTION.md
  images/
    train/
    val/
  labels/
    train/
    val/
```

Each image must have a matching `.txt` label file at the same relative path
under `labels`. Labels use the standard YOLO format:

```text
class_id x_center y_center width height
```

Coordinates must be normalized from 0 to 1. Since this is a one-class model,
the only class ID is `0`, named by `dataset.target_class` in the config. Empty
label files are valid for images with no target bottles.

Update `data/pet_bottles/data.yaml` if your split folder names differ. If your
current labels include multiple classes, filter them to PET bottles and remap
those annotations to class ID 0 before training. The validator rejects
multi-class data rather than silently training for the wrong target.

## 3. Configure and run

Edit `configs/default.yaml` to change the dataset YAML, target class, base
model, epochs, image size, batch size, device, output directories, or inference
thresholds. Paths in this config are relative to the config file. Change
`target_class` and the dataset YAML `names` together when using your own labels.

```powershell
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli validate
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli train
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli evaluate
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli predict --source path\to\image.jpg
```

Training settings can be overridden for a run:

```powershell
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli train --epochs 150 --imgsz 960 --batch 8 --device 0
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli predict --source path\to\images --weights path\to\best.pt
```

Training runs validation and writes metrics/checkpoints to the configured run
directory. `evaluate` and `predict` automatically use the most recently
modified `best.pt` in that run family; use `--weights` to select a specific
checkpoint.

## 4. Run in a browser

Start the local browser interface from the project root:

```powershell
.\.venv\Scripts\python.exe -m pet_bottle_detector.cli web
```

Open `http://127.0.0.1:8000`, choose a PNG, JPEG, or WebP image, set the
confidence threshold, and select **Detect**. Or select **Start camera** to run
repeated live detection on camera frames; the browser requests camera access
only after that button is clicked. Select **Stop camera** to release it. The
server loads the latest checkpoint automatically. Stop it with `Ctrl+C`. To
use a different checkpoint or port, pass `--weights path\to\best.pt` or
`--port 8001`.

The included TACO starter checkpoint detects generic plastic bottles; it is not
a verified PET-only model. Images and camera frames are processed by the local
server.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
