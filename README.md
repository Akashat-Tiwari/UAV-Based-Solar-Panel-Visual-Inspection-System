# UAV-Based Solar Panel Visual Inspection System

An automated, computer-vision pipeline for capturing and analyzing aerial drone survey imagery of photovoltaic (PV) solar farms. The system supports multi-modal inspection (Thermal IR & RGB Optical) to detect cell fractures, bypass diode failures, hotspots, and soiling.

---

## Project Architecture

```text
UAV-Based-Solar-Panel-Visual-Inspection-System/
├── data/
│   ├── original/           # Raw UAV aerial frames (Thermal IR & RGB Optical)
│   ├── processed/          # CLAHE-enhanced and segmented ROI crops
│   └── ground_truth/       # Defect annotations & benchmarks
├── outputs/
│   ├── annotated/          # Bounding-box overlaid survey frames
│   └── reports/            # Inspection logs (CSV, HTML, PDF)
├── src/
│   ├── __init__.py         # Package exports
│   ├── preprocessing.py    # [Member 2] Image loading, CLAHE, deskew, panel segmentation
│   ├── detection.py        # [Member 3] Multi-modal defect classification & anomaly detection
│   ├── evaluation.py       # [Member 3] IoU, Precision, Recall, and F1-score evaluation
│   ├── visualization.py    # [Member 4] Bounding-box annotations & thermal colormaps
│   ├── reporting.py        # [Member 4] Executive HTML & engineering PDF audit reports
│   └── pipeline.py         # End-to-end inspection orchestrator
├── tests/
│   ├── test_preprocessing.py  # [Member 2]
│   ├── test_detection.py      # [Member 3]
│   └── test_reporting.py      # [Member 4]
├── main.py                 # Entry point - runs the full pipeline
├── requirements.txt
└── .gitignore
```

## Module Ownership

| Member | Modules | Key Classes |
|--------|---------|-------------|
| **Member 2** | `preprocessing.py` | `ImagePreprocessor`, `PanelSegmenter` |
| **Member 3** | `detection.py`, `evaluation.py` | `AnomalyDetector`, `Evaluator` |
| **Member 4** | `visualization.py`, `reporting.py` | `Visualizer`, `ReportGenerator` |

## Setup & Run

```bash
git clone https://github.com/Akashat-Tiwari/UAV-Based-Solar-Panel-Visual-Inspection-System.git
cd UAV-Based-Solar-Panel-Visual-Inspection-System
pip install -r requirements.txt
python main.py
```

## Run Tests

```bash
python -m unittest discover -s tests
```
