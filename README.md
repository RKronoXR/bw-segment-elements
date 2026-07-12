# Bitewing Element Segmentation

Instance segmentation of anatomical, restorative, pathological, and proximal-side elements in bitewing radiographs using Ultralytics YOLO11 segmentation.

> [!WARNING]
> **Research-use warning**
>
> This repository is intended for research, software demonstrations, and model development. It is not a certified medical device and must not be used as the sole basis for clinical decisions.

## Quick Start

The commands below provide the shortest path to launch the graphical interface on a supported Linux or WSL system after the required software and a compatible `best.pt` model are available.

### Fastest possible GUI start

```bash
git clone https://github.com/RKronoXR/bw-segment-elements.git
cd bw-segment-elements
docker compose build

mkdir -p \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights

cp /absolute/path/to/best.pt \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt

docker compose run --rm --service-ports \
bw-segment python3 src/webapp/app.py
```

Then open:

```text
http://localhost:7860
```

## Table of Contents

- [Capabilities](#capabilities)
- [Limitations Before You Start](#limitations-before-you-start)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Clone and Build](#clone-and-build)
- [GPU Verification](#gpu-verification)
- [Data Preparation](#data-preparation)
- [Smoke Test](#smoke-test)
- [Training](#training)
- [Monitoring](#monitoring)
- [Inference](#inference)
- [Web Application](#web-application)
- [Generated Results](#generated-results)
- [Using a Trained Model](#using-a-trained-model)
- [Troubleshooting](#troubleshooting)
- [Updating and Removing the Project](#updating-and-removing-the-project)
- [Data and Artifact Policy](#data-and-artifact-policy)
- [Project Structure](#project-structure)
- [Final Checklist](#final-checklist)

## Capabilities

The project currently supports:

- Training YOLO11 segmentation models.
- Running a mandatory one-epoch smoke test before long training.
- Running five predefined long-training experiments.
- Segmenting one image or a directory of images from the command line.
- Launching a Gradio graphical interface.
- Showing predicted contours or bounding boxes.
- Filtering predictions by class and confidence.
- Downloading the visualized prediction.
- Downloading prediction contours as JSON from the graphical interface.
- Showing original annotations in Developer Mode when matching YOLO labels are available locally.
- Switching between locally discovered trained models in Developer Mode.

The current class list is:

| ID | Class |
|---:|---|
| 0 | Caries |
| 1 | Dental Pulp |
| 2 | Enamel |
| 3 | Dentine |
| 4 | Horizontal Bone Loss |
| 5 | Alveolar Bone Level |
| 6 | Filling-Normal Margin |
| 7 | Overhanging Normal Margin |
| 8 | Root Canal Filling |
| 9 | Pulp Stone |
| 10 | other |
| 11 | proximal_side |

Class names are case-sensitive.

## Limitations Before You Start

A fresh clone is **not immediately ready for inference or training**.

The repository intentionally does not include:

- Raw images.
- Processed images.
- Annotation CSV files.
- YOLO labels.
- Trained `.pt` model files.
- Training outputs.
- Generated predictions.

To run inference, you must obtain a compatible trained `best.pt` file.

To train a model, you must obtain the original images and annotation CSV files and convert them into the YOLO segmentation structure described below.

The current graphical interface loads this path when it starts:

```text
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt
```

If this file does not exist, the graphical interface will fail during startup.

## System Requirements

### Recommended

- Ubuntu 22.04 or a recent Linux distribution.
- NVIDIA GPU.
- Working NVIDIA driver.
- Docker Engine.
- Docker Compose plugin.
- NVIDIA Container Toolkit.
- Git.

### Windows

Use:

- Windows 11.
- WSL2 with Ubuntu.
- A compatible NVIDIA driver for WSL2.
- Docker Desktop with WSL integration enabled.

Run all commands from the Ubuntu/WSL terminal, not from the Windows Command Prompt.

For best file-system performance, clone the repository inside the Linux home directory, for example:

```bash
cd ~
mkdir -p Workspace
cd Workspace
```

### macOS

The current Docker configuration requires an NVIDIA GPU through:

```yaml
gpus: all
```

The web application and training scripts also use CUDA device `0`.

For this reason, the repository is not currently configured for native macOS execution.

### CPU-only computers

CPU-only execution is not currently supported without modifying the Docker configuration and Python code because the project explicitly requests an NVIDIA GPU and uses `device=0`.

## Installation

### 1. Install Git

Ubuntu or WSL:

```bash
sudo apt update
sudo apt install -y git
```

Verify:

```bash
git --version
```

### 2. Install Docker

Install Docker Engine on Linux, or Docker Desktop on Windows.

Verify:

```bash
docker --version
docker compose version
```

Both commands must complete without errors.

### 3. Verify the NVIDIA driver

Run:

```bash
nvidia-smi
```

You should see the NVIDIA GPU name, driver version, memory information, and running GPU processes.

If `nvidia-smi` is not found or reports an error, fix the NVIDIA driver before continuing.

### 4. Install NVIDIA Container Toolkit

Linux users must install NVIDIA Container Toolkit and configure Docker to use it.

After installation, restart Docker:

```bash
sudo systemctl restart docker
```

Windows users should ensure that Docker Desktop is using the WSL2 backend and that GPU support is enabled.

## Clone and Build

Choose a working directory:

```bash
cd ~/Workspace
```

Clone the repository:

```bash
git clone https://github.com/RKronoXR/bw-segment-elements.git
```

Enter the repository:

```bash
cd bw-segment-elements
```

Build the Docker image:

```bash
docker compose build
```

The first build may download several large Docker layers and Python packages.

Verify that the image exists:

```bash
docker compose images
```

## GPU Verification

First, test GPU access with the same CUDA family used by the project:

```bash
docker run --rm --gpus all \
  nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 \
  nvidia-smi
```

Then verify CUDA from inside the project container:

```bash
docker compose run --rm bw-segment python3 -c \
"import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected result:

```text
CUDA available: True
GPU: <your NVIDIA GPU name>
```

Do not start training if `CUDA available` is `False`.

## Data Preparation

The conversion script is:

```text
src/data/convert_csv_to_yolo.py
```

It combines:

- A 100-image dataset used for train and validation.
- A 25-image dataset used entirely for testing.
- Base contour annotations.
- Optional proximal-side bounding-box annotations.

### Required base annotation CSV columns

Both base annotation CSV files must contain:

```text
bitewing
element
contour
```

Example:

```csv
bitewing,element,contour
1,Caries,"[[100, 120], [112, 118], [118, 132], [104, 140]]"
1,Enamel,"[[50, 60], [80, 55], [90, 90], [55, 95]]"
```

Requirements:

- `bitewing` identifies the image.
- `element` must match a supported class name.
- `contour` must contain at least three coordinate pairs.
- Coordinates must be pixel coordinates.
- The contour must be stored as a Python-style list of `[x, y]` points.

These rare classes are automatically mapped to `other`:

```text
Crown
Implant Supported Crown
Post
```

Unknown class names are skipped.

### Optional proximal-side CSV columns

The proximal-side CSV files must contain:

```text
bitewing
x1
y1
x2
y2
```

Example:

```csv
bitewing,x1,y1,x2,y2
1,100,150,140,230
1,145,152,185,228
```

Each bounding box is converted into a four-point segmentation polygon and assigned to:

```text
proximal_side
```

### Recommended local directory structure

```text
data/
└── external/
    ├── dataset100/
    │   ├── images/
    │   ├── annotations.csv
    │   └── proximal_sides.csv
    └── dataset25/
        ├── images/
        ├── annotations.csv
        └── proximal_sides.csv
```

Image filenames must correspond to the `bitewing` identifier.

The converter checks these filename variants:

```text
1.png
01.png
001.png
```

It also supports PNG, TIF, TIFF, JPG, and JPEG extensions.

### Convert the dataset

Run:

```bash
docker compose run --rm bw-segment \
python3 src/data/convert_csv_to_yolo.py \
  --csv100 data/external/dataset100/annotations.csv \
  --images100 data/external/dataset100/images \
  --csv25 data/external/dataset25/annotations.csv \
  --images25 data/external/dataset25/images \
  --proximal_csv100 data/external/dataset100/proximal_sides.csv \
  --proximal_csv25 data/external/dataset25/proximal_sides.csv \
  --out data/yolo_with_proximal_sides \
  --val_fraction 0.20 \
  --seed 42
```

### Expected split

With 100 source images and `--val_fraction 0.20`:

```text
Train: 80 images
Validation: 20 images
Test: 25 images
```

The exact train and validation membership is reproducible when the same seed is used.

### Expected generated structure

```text
data/yolo_with_proximal_sides/
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### Verify the generated dataset

Show the YAML file:

```bash
cat data/yolo_with_proximal_sides/data.yaml
```

Count images:

```bash
find data/yolo_with_proximal_sides/images/train -type f | wc -l
find data/yolo_with_proximal_sides/images/val -type f | wc -l
find data/yolo_with_proximal_sides/images/test -type f | wc -l
```

Count labels:

```bash
find data/yolo_with_proximal_sides/labels/train -type f -name "*.txt" | wc -l
find data/yolo_with_proximal_sides/labels/val -type f -name "*.txt" | wc -l
find data/yolo_with_proximal_sides/labels/test -type f -name "*.txt" | wc -l
```

Check one label:

```bash
head -n 3 data/yolo_with_proximal_sides/labels/train/*.txt
```

Each YOLO segmentation row must contain:

```text
class_id x1 y1 x2 y2 x3 y3 ...
```

All coordinates must be normalized between `0` and `1`.

## Smoke Test

Always run the smoke test before starting long training.

The smoke-test script is:

```text
src/training/smoke_train_yolo_seg_proximal.py
```

It uses:

- YOLO11m segmentation.
- Image size `1024`.
- One epoch.
- Batch size `4`.
- CUDA device `0`.
- Two data-loader workers.

Run:

```bash
docker compose run --rm bw-segment \
python3 src/training/smoke_train_yolo_seg_proximal.py
```

The smoke test is successful only when:

- The dataset loads.
- Training completes one epoch.
- Validation completes.
- No CUDA out-of-memory error occurs.
- A run directory is created.
- `best.pt` or `last.pt` is saved.

Find the generated weights:

```bash
find runs -type f \( -name "best.pt" -o -name "last.pt" \) -print
```

Do not start the full workflow if the smoke test fails.

## Training

The long-training script is:

```text
src/training/overnight_train_yolo_seg_proximal.py
```

It runs five experiments sequentially:

| Model | Image size | Batch | Augmentation |
|---|---:|---:|---|
| YOLO11m-seg | 1024 | 16 | Light |
| YOLO11m-seg | 1280 | 8 | Light |
| YOLO11s-seg | 1280 | 16 | Light |
| YOLO11s-seg | 1536 | 8 | Very light |
| YOLO11n-seg | 1536 | 16 | Very light |

Shared settings:

```text
Maximum epochs: 500
Early-stopping patience: 25
Checkpoint interval: 10 epochs
GPU: device 0
Workers: 2
Validation: enabled
Plots: enabled
Best model: saved
Pretrained weights: enabled
```

Start training and save a terminal log:

```bash
mkdir -p logs

docker compose run --rm bw-segment bash -lc \
'python3 src/training/overnight_train_yolo_seg_proximal.py 2>&1 | tee logs/overnight_training.log'
```

The container has access to the repository through a mounted volume, so training outputs and logs remain on the host computer.

### Important GPU-memory warning

The predefined experiments use batch sizes up to `16` and image sizes up to `1536`.

If CUDA reports an out-of-memory error:

1. Stop training.
2. Open `src/training/overnight_train_yolo_seg_proximal.py`.
3. Reduce the failing experiment's batch size.
4. Run the one-epoch smoke test again.
5. Restart the long workflow only after the smoke test succeeds.

Recommended batch-size reduction sequence:

```text
16 → 8 → 4 → 2 → 1
```

Reduce image size only when reducing batch size is insufficient.

## Monitoring

### Show the most recent proximal training run

```bash
docker compose run --rm bw-segment \
python3 src/training/check_current_proximal_training.py
```

This reports:

- Latest run directory.
- Number of recorded epochs.
- Most recent metrics row.
- Whether `best.pt` exists.
- Whether `last.pt` exists.

### Check all expected long-training models

```bash
docker compose run --rm bw-segment \
python3 src/training/check_finished_proximal_models.py
```

This reports the status of the five predefined experiments.

### Compare completed models

```bash
docker compose run --rm bw-segment \
python3 src/training/summarize_proximal_yolo_results.py
```

The summary is saved to:

```text
runs/segment/proximal_model_comparison.csv
```

Models are sorted by mask mAP50.

### Watch the training log

From another terminal:

```bash
tail -f logs/overnight_training.log
```

Press `Ctrl+C` to stop watching the log. This does not stop training.

## Inference

The command-line inference script is:

```text
src/inference/predict_contours_clean.py
```

### Supported arguments

| Argument | Required | Default | Description |
|---|---:|---:|---|
| `--weights` | Yes | None | Path to a YOLO segmentation `.pt` file |
| `--source` | Yes | None | Input image, directory, or other Ultralytics-supported source |
| `--out` | Yes | None | Output directory |
| `--imgsz` | No | `1280` | Inference image size |
| `--conf` | No | `0.40` | Confidence threshold |
| `--device` | No | `0` | CUDA device |
| `--show_text` | No | Disabled | Draw class and confidence text |
| `--only_class` | No | None | Save only one class |
| `--thickness` | No | `2` | Contour line thickness |

### Example 1: Infer one image

Create an input directory:

```bash
mkdir -p data/inference_inputs
mkdir -p outputs/inference
```

Copy an image into it:

```bash
cp /absolute/path/to/example.tif data/inference_inputs/example.tif
```

Run inference:

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt \
  --source data/inference_inputs/example.tif \
  --out outputs/inference \
  --imgsz 1280 \
  --conf 0.40 \
  --device 0
```

Check the result:

```bash
ls -lh outputs/inference
```

### Example 2: Infer all images in a directory

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt \
  --source data/inference_inputs \
  --out outputs/inference \
  --imgsz 1280 \
  --conf 0.40 \
  --device 0
```

### Example 3: Show text labels

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt \
  --source data/inference_inputs \
  --out outputs/inference_with_labels \
  --show_text
```

### Example 4: Draw only caries predictions

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt \
  --source data/inference_inputs \
  --out outputs/caries_only \
  --only_class "Caries"
```

### Example 5: Draw only a class containing spaces

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt \
  --source data/inference_inputs \
  --out outputs/pulp_only \
  --only_class "Dental Pulp"
```

Use quotation marks around class names containing spaces.

### Command-line inference output

The command-line script saves copies of the source images with predicted contours drawn on them.

It does not currently save JSON. Use the graphical interface when contours JSON is required.

## Web Application

Make sure the default `best.pt` file exists before starting.

Run:

```bash
docker compose run --rm --service-ports \
bw-segment python3 src/webapp/app.py
```

Wait until the terminal shows:

```text
Running on local URL: http://0.0.0.0:7860
```

Open this address in a browser:

```text
http://localhost:7860
```

### Normal workflow

1. Click **Upload bitewing**.
2. Select a PNG, JPG, JPEG, TIF, or TIFF file.
3. Wait for the initial prediction.
4. Select the classes to display.
5. Adjust the confidence threshold.
6. Choose **Contours** or **Bounding boxes**.
7. Enable **Show labels** when class names and confidence values are needed.
8. Click **Run segmentation again** after changing relevant settings.
9. Download the visualized image.
10. Download the contours JSON when structured prediction output is needed.

### Developer Mode

Developer Mode is intended for model development and debugging.

When enabled, it can:

- Show the locally discovered trained models.
- Load a selected model.
- Show original ground-truth annotations when the uploaded image has a matching YOLO label file.
- Compare predictions with local annotations.

The application searches for trained models under:

```text
runs/segment/runs/segment/outputs
runs/segment/outputs
```

It searches recursively for:

```text
weights/best.pt
```

Ground-truth labels are searched under:

```text
data/yolo_with_proximal_sides/labels/test
data/yolo_with_proximal_sides/labels/val
data/yolo_with_proximal_sides/labels/train
```

The uploaded image filename and YOLO label filename must share the same stem.

Example:

```text
Uploaded image: 025.tif
Expected label: 025.txt
```

### Stop the graphical interface

Return to the terminal and press:

```text
Ctrl+C
```

## Generated Results

A completed Ultralytics training run normally contains:

```text
weights/best.pt
weights/last.pt
results.csv
results.png
args.yaml
confusion_matrix.png
confusion_matrix_normalized.png
MaskPR_curve.png
MaskF1_curve.png
MaskP_curve.png
MaskR_curve.png
val_batch*_labels.jpg
val_batch*_pred.jpg
```

The exact file list can vary with the installed Ultralytics version.

### Most important files

#### `weights/best.pt`

The checkpoint with the best validation performance according to the trainer.

Use this file for normal inference and final evaluation.

#### `weights/last.pt`

The checkpoint saved at the final completed epoch.

This is useful for resuming interrupted training or comparing the last epoch with the best epoch.

#### `results.csv`

One row per epoch with training losses, validation losses, learning rates, and metrics.

#### `results.png`

A visual summary of the training curves.

Look for:

- Training and validation losses decreasing.
- Validation metrics improving.
- Large divergence between training and validation indicating possible overfitting.
- Unstable curves indicating optimization or data issues.

#### `confusion_matrix_normalized.png`

Shows how often each true class is predicted as every possible class.

High values on the diagonal are desirable.

Large off-diagonal values identify commonly confused classes.

#### `MaskPR_curve.png`

Precision-recall performance for segmentation masks.

Curves closer to the upper-right region indicate better performance.

#### `MaskF1_curve.png`

F1 score across confidence thresholds.

This can help choose an inference confidence threshold.

#### `val_batch*_pred.jpg`

Representative validation predictions generated during evaluation.

Inspect these images for:

- Missed lesions.
- False positives.
- Incorrect class assignments.
- Poor contours.
- Systematic failures on specific image types.

### Find all trained models

```bash
find runs -type f -path "*/weights/best.pt" -print
```

Because historical runs may exist under two possible roots, inspect both:

```text
runs/segment/outputs
runs/segment/runs/segment/outputs
```

## Using a Trained Model

### Add a trained model

### Option A: Use the exact path expected by the graphical interface

Create the required directory:

```bash
mkdir -p \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights
```

Copy the trained model:

```bash
cp /absolute/path/to/best.pt \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt
```

Confirm that the file exists:

```bash
ls -lh \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt
```

### Option B: Use another model only for command-line inference

The command-line inference script accepts any compatible YOLO segmentation `.pt` file through `--weights`.

Example:

```text
models/my_model/best.pt
```

The `.pt` file is ignored by Git and will remain local.

### Use a newly trained model

### Command-line inference

Pass the new path directly through `--weights`.

Example:

```bash
docker compose run --rm bw-segment \
python3 src/inference/predict_contours_clean.py \
  --weights runs/segment/outputs/training_proximal/MY_RUN/weights/best.pt \
  --source data/inference_inputs \
  --out outputs/my_run_predictions
```

### Graphical interface

The graphical interface must find a model at its default startup path.

Copy a selected trained model to that location:

```bash
mkdir -p \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights
```

Then copy the selected model:

```bash
cp runs/segment/outputs/training_proximal/MY_RUN/weights/best.pt \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt
```

Restart the graphical interface after replacing the file.

## Troubleshooting

### Error: `could not select device driver ... with capabilities: [[gpu]]`

Cause:

Docker cannot access the NVIDIA runtime.

Check:

```bash
nvidia-smi
docker info
```

Then test:

```bash
docker run --rm --gpus all \
nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 \
nvidia-smi
```

Install or repair NVIDIA Container Toolkit if this test fails.

---

### `CUDA available: False`

Cause:

The container cannot access the GPU.

Run:

```bash
docker compose run --rm bw-segment python3 -c \
"import torch; print(torch.cuda.is_available())"
```

Do not train until the result is:

```text
True
```

---

### Error: model file does not exist

Typical cause:

The repository was cloned without a trained `.pt` file.

Check:

```bash
find . -type f -name "*.pt" -print
```

For the graphical interface, confirm this exact file:

```bash
ls -lh \
runs/segment/runs/segment/outputs/training_proximal/yolo11m_1280_b8_lightaug_proximal_e500/weights/best.pt
```

---

### Error: `Address already in use` or port `7860` is busy

Show running containers:

```bash
docker ps
```

Stop the previous container:

```bash
docker stop <container_id>
```

Then launch the interface again.

---

### Docker permission denied on Linux

Temporary solution:

```bash
sudo docker compose build
```

Recommended configuration:

```bash
sudo usermod -aG docker "$USER"
```

Log out and log in again before retrying Docker without `sudo`.

---

### CUDA out-of-memory error

Reduce the batch size in the training script.

Recommended sequence:

```text
16 → 8 → 4 → 2 → 1
```

Then rerun the one-epoch smoke test.

You can also reduce `imgsz`, but this changes the image resolution used by the model.

---

### Graphical interface starts but no prediction appears

Check:

1. The uploaded file is PNG, JPG, JPEG, TIF, or TIFF.
2. The default model exists.
3. CUDA is available.
4. The terminal does not show an exception.
5. The selected confidence threshold is not too high.
6. At least one class is selected.

Try a confidence threshold of:

```text
0.05
```

This threshold is useful for debugging, not necessarily for final use.

---

### Developer Mode does not show ground truth

Check that:

- Developer Mode is enabled.
- The image filename stem matches a label filename stem.
- The label is located in train, validation, or test labels.
- The label contains YOLO segmentation polygons.
- The selected classes include the annotated class.

Example:

```text
Image: data/yolo_with_proximal_sides/images/test/025.tif
Label: data/yolo_with_proximal_sides/labels/test/025.txt
```

---

### Ultralytics configuration-directory warning

The project sets:

```text
YOLO_CONFIG_DIR=/app/internal_docs/ultralytics_config
```

Create the local directory:

```bash
mkdir -p internal_docs/ultralytics_config
chmod -R u+rwX internal_docs
```

If Ultralytics falls back to `/tmp/Ultralytics`, the application may still run, but the warning indicates that the configured directory is not writable.

---

### Docker image is outdated after pulling repository changes

Update the repository:

```bash
git pull
```

Rebuild:

```bash
docker compose build --no-cache
```

Then rerun the desired command.

---

### Windows path errors

Run commands inside WSL and use Linux paths.

Correct:

```text
/home/ric/Workspace/bw-segment-elements
```

Avoid passing Windows paths such as:

```text
C:\Users\Ric\...
```

directly to commands running inside the Linux container.

---

### No training images found

Check the generated YAML:

```bash
cat data/yolo_with_proximal_sides/data.yaml
```

Then verify the folders:

```bash
find data/yolo_with_proximal_sides/images -maxdepth 2 -type f | head
find data/yolo_with_proximal_sides/labels -maxdepth 2 -type f | head
```

Regenerate the YOLO dataset if paths or files are missing.

## Updating and Removing the Project

### Update the code

```bash
cd ~/Workspace/bw-segment-elements
git pull
docker compose build
```

### Stop project containers

```bash
docker compose down
```

### Show project containers

```bash
docker ps -a
```

### Remove the project Docker image

First show the image name:

```bash
docker compose images
```

Then remove it:

```bash
docker image rm <image_name_or_id>
```

This does not delete the repository, datasets, models, or results stored in the project directory.

### Delete the entire local project

Warning: this also deletes all local datasets, models, results, and logs stored inside the repository directory.

```bash
cd ~/Workspace
rm -rf bw-segment-elements
```

## Data and Artifact Policy

The repository excludes the following from Git:

- Raw datasets.
- Processed datasets.
- Annotation files.
- YOLO datasets.
- Training outputs.
- Logs.
- Model weights.
- Prediction outputs.
- PNG, JPG, JPEG, TIF, and TIFF images.
- CSV files.
- ONNX and TensorRT artifacts.

Do not force-add clinical images, annotations, model files, or generated outputs to Git without explicit approval.

Before using clinical or research data:

- Confirm that its use is legally and ethically authorized.
- Remove directly identifying information.
- Follow the applicable institutional data-management procedure.
- Store data only in approved locations.
- Never publish data or model artifacts unless permission and licensing are clear.

## Project Structure

```text
bw-segment-elements/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── data/
│   ├── external/                         # Local source data, not committed
│   └── yolo_with_proximal_sides/         # Generated YOLO dataset, not committed
├── internal_docs/                        # Local notes and Ultralytics configuration
├── logs/                                 # Local training logs
├── outputs/                              # Local inference outputs
├── runs/                                 # Local training outputs and model weights
└── src/
    ├── data/
    │   └── convert_csv_to_yolo.py
    ├── inference/
    │   └── predict_contours_clean.py
    ├── training/
    │   ├── smoke_train_yolo_seg_proximal.py
    │   ├── overnight_train_yolo_seg_proximal.py
    │   ├── check_current_proximal_training.py
    │   ├── check_finished_proximal_models.py
    │   └── summarize_proximal_yolo_results.py
    └── webapp/
        └── app.py
```

## Final Checklist

### Minimal quick-start checklist

Use this checklist for a new computer:

```text
[ ] Install Git
[ ] Install Docker
[ ] Install NVIDIA driver
[ ] Install NVIDIA Container Toolkit
[ ] Verify nvidia-smi
[ ] Clone the repository
[ ] Run docker compose build
[ ] Verify CUDA from the container
[ ] Add a compatible best.pt model
[ ] Add input images or prepare the training dataset
[ ] Run the one-epoch smoke test before long training
[ ] Launch the GUI or run command-line inference
```
