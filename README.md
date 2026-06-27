# Image Analyst Module — Multimodal Crime/Incident Report Analyzer

**Modality:** Crime scene / accident scene photographs
**Role:** Detect objects, classify scene type, extract visible text → structured CSV row per image.

## Pipeline

| Stage | Technique | Library |
|---|---|---|
| Object Detection | Pretrained YOLOv8n (COCO classes, no training) | `ultralytics` |
| Scene Classification | Roboflow pretrained fire-detection model (fallback: HSV color heuristic) | `inference-sdk`, `opencv-python`, `numpy` |
| Text Extraction | OCR on preprocessed (denoised + thresholded) image | `pytesseract` |
| Output | One CSV row per image | `csv` (stdlib) |

## Setup

```bash
pip install -r requirements.txt
```

You also need the **Tesseract OCR engine binary** installed on your system:

- **macOS:** `brew install tesseract`
- **Windows:** installer from https://github.com/UB-Mannheim/tesseract/wiki
- **Linux:** `sudo apt-get install tesseract-ocr`

## Usage

```bash
python src/image_analyzer.py --input sample_images --output output/image_report.csv
```

Output schema:

| Image_ID | Scene_Type | Objects_Detected | Text_Extracted | Confidence_Score |
|---|---|---|---|---|
| IMG_034 | Fire Scene | fire, smoke | MAIN ST | 0.94 |

## Scene classification model

Real pretrained fire-detection model from Roboflow Universe:
https://universe.roboflow.com/fire-detection/fire-detection-data-pre
(model `fire-detection-data-pre/4`, 2,000 images, class: `fire`)

Published metrics: mAP@50 58.8%, Precision 60.1%, Recall 61.5%.

Set your API key as an environment variable before running:
```bash
export ROBOFLOW_API_KEY="your_key_here"
```

If unset, the script falls back to an HSV color-heuristic baseline automatically.

## Files

```
image_analyzer/
├── src/image_analyzer.py
├── sample_images/
├── output/image_report.csv
├── requirements.txt
└── README.md
```