# Bitewing Element Segmentation

AI project for instance segmentation of anatomical and pathological elements in bitewing radiographs.

## Current model

Framework: YOLO11 segmentation

Best model: yolo11m_1024_b16_lightaug_e500

Best test performance:

| Metric | Value |
|---|---:|
| Mask mAP50 | 0.512 |
| Mask mAP50-95 | 0.271 |
| Caries mask recall | 0.400 |

## Classes

- Caries
- Dental Pulp
- Enamel
- Dentine
- Horizontal Bone Loss
- Alveolar Bone Level
- Filling-Normal Margin
- Overhanging Normal Margin
- Root Canal Filling
- Pulp Stone
- other

## Run web demo

Run:

    docker compose run --rm --service-ports bw-segment python3 src/webapp/app.py

Then open:

    http://localhost:7860

## Web demo features

- Upload PNG, JPG, TIFF
- Automatic segmentation after upload
- Original image preview
- Predicted contour preview
- Class checkboxes
- Confidence threshold slider
- Optional labels
- Download segmented image
- Download contours JSON

## Data policy

Raw images, processed images, annotations, model outputs, logs, and internal notes are excluded from GitHub by .gitignore.

Do not upload data unless explicitly approved.
