<div align="center">

# Autonomous UAV-Based Photovoltaic Solar Farm Visual & Thermal Inspection System
### Multi-Modal Aerial Thermography and Computer Vision Pipeline for Photovoltaic Asset Health Auditing

[![Python](https://img.shields.io/badge/PYTHON-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OPENCV-5.0.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NUMPY-SCIENTIFIC%20COMPUTING-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/PANDAS-DATA%20ANALYSIS-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![ReportLab](https://img.shields.io/badge/REPORTLAB-PDF%20ENGINE-D12424?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](https://www.reportlab.com/)
[![Git](https://img.shields.io/badge/GIT-VERSION%20CONTROL-F05032?style=for-the-badge&logo=git&logoColor=white)](https://git-scm.com/)
[![License](https://img.shields.io/badge/LICENSE-MIT-222222?style=for-the-badge)](LICENSE)

</div>

---

## Executive Summary & Engineering Problem Statement

Utility-scale photovoltaic (PV) solar farms span hundreds of hectares and encompass hundreds of thousands of individual solar panels. Ensuring the operational reliability and maximum energy yield of these installations requires continuous fault screening. Traditional manual maintenance protocols rely on technicians walking array corridors with handheld infrared pyrometers or visual inspection tools. This approach presents severe industrial limitations:

- **Operational Inefficiency**: Manual surveying requires days to weeks per megawatt, restricting inspection frequency and allowing progressive cell degradation to go unnoticed.
- **Safety Hazards**: Technicians are exposed to high-voltage direct-current strings, rough terrain, and extreme solar irradiance.
- **Financial and Capacity Losses**: Undetected localized shunts, cracked solar wafers, and failed bypass diodes lead to severe power clipping, premature string degradation, and potential fire hazards via thermal runaway.

This project delivers an automated, drone-deployable computer vision and thermographic diagnostic pipeline. Operating on dual-sensor aerial drone imagery (Long-Wave Infrared Thermography and High-Resolution RGB Optical Imagery), the system autonomously segments solar array layouts into individual panel regions of interest, detects and classifies structural and thermal anomalies, benchmarks detections against ground truth annotations, and generates executive and engineering audit reports in CSV, interactive HTML, and PDF formats.

---

## System Architecture & End-to-End Pipeline

The inspection architecture operates through five decoupled functional stages: Ingestion, Preprocessing & Conditioning, Anomaly Detection & Scoring, Benchmark Evaluation, and Visualization & Auditing.

```mermaid
flowchart TD
    subgraph INGESTION["1. Aerial Ingestion & Ingress"]
        D1["Raw UAV Radiometric Thermal IR Frame (.jpg / .tiff)"]
        D2["Raw UAV High-Resolution RGB Optical Frame (.jpg / .png)"]
    end

    subgraph PREPROCESSING["2. Image Conditioning & Segmentation (Member 2)"]
        P1["Modality Auto-Detection<br>(Color Variance & Spectral Dispersion)"]
        P2["Contrast Limited Adaptive Histogram Equalization<br>(CLAHE Tile 8x8, Clip 3.0)"]
        P3["Perspective Rectification & Gimbal Deskewing"]
        P4["Contour & Adaptive Grid Panel Segmentation"]
        P5["Spatial Coordinate Indexing: PV-Row(i)-Module(j)"]
    end

    subgraph DETECTION["3. Anomaly & Defect Detection Engine (Member 3)"]
        A1["Thermal IR Branch"]
        A2["RGB Optical Branch"]
        T1["Delta-T Radiometric Anomaly Extraction"]
        T2["Localized Hotspot Detection (Delta-T >= 10 C)"]
        T3["Bypass Diode Open-Circuit Identification"]
        O1["Multi-Scale Edge & Morphological Profiling"]
        O2["Micro-Crack & Structural Fracture Identification"]
        O3["Surface Soiling, Dust & Shading Masking"]
        S1["Defect Severity & Impact Scoring:<br>CRITICAL | WARNING | ADVISORY"]
    end

    subgraph EVALUATION["4. Quantitative Benchmark Evaluation (Member 3)"]
        E1["Ground Truth Annotation Loader"]
        E2["Spatial Intersection over Union (IoU) Matching"]
        E3["Statistical Metrics: TP, FP, FN, Precision, Recall, F1"]
    end

    subgraph REPORTING["5. Multi-Modal Visualization & Auditing (Member 4)"]
        V1["Color-Coded Bounding Box & Severity Tag Overlay"]
        V2["Side-by-Side Dual-Modality Comparison Views"]
        R1["Fleet Health Index (FHI) & Capacity Loss Computation"]
        R2["Structured CSV Defect Registry Generation"]
        R3["Responsive Executive HTML Audit Dashboard"]
        R4["Engineering PDF Technical Audit (ReportLab)"]
    end

    INGESTION --> PREPROCESSING
    P1 --> P2 --> P3 --> P4 --> P5
    P5 --> DETECTION
    P5 -.-> A1 & A2
    A1 --> T1 --> T2 & T3
    A2 --> O1 --> O2 & O3
    T2 & T3 & O2 & O3 --> S1
    S1 --> EVALUATION & REPORTING
    E1 & S1 --> E2 --> E3
    S1 --> V1 & V2
    S1 --> R1 --> R2 & R3 & R4
```

---

## Runtime Execution Sequence

The sequence diagram below models the synchronous lifecycle of a batch inspection mission executed through `SolarInspectionPipeline`.

```mermaid
sequenceDiagram
    autonumber
    actor Operator as UAV Field Engineer
    participant Main as main.py (CLI Entry Point)
    participant Pipe as SolarInspectionPipeline
    participant Prep as ImagePreprocessor (Member 2)
    participant Seg as PanelSegmenter (Member 2)
    participant Det as AnomalyDetector (Member 3)
    participant Eval as Evaluator (Member 3)
    participant Vis as Visualizer (Member 4)
    participant Rep as ReportGenerator (Member 4)

    Operator->>Main: Execute Inspection Command
    Main->>Pipe: execute_batch("data/original")
    loop For Each Aerial Survey Image
        Pipe->>Prep: load_image(file_path)
        Pipe->>Prep: detect_modality(image, filename)
        Prep-->>Pipe: Sensor Modality (THERMAL_IR | RGB_OPTICAL)
        Pipe->>Prep: apply_clahe(image, clip_limit=3.0)
        Pipe->>Seg: segment_panels(conditioned_image)
        Seg-->>Pipe: List of Indexed Panel ROIs [PV-Rxx-Mxx, Bounding Box, ROI]
        Pipe->>Det: analyze_panels(panels, modality)
        Det-->>Pipe: Detected Anomalies (Type, Delta-T, Severity, Confidence)
        Pipe->>Vis: draw_annotations(image, defects)
        Vis-->>Pipe: Annotated Frame Buffer
        Pipe->>Vis: save_image(annotated_buffer, outputs/annotated/)
    end
    Pipe->>Eval: evaluate(all_detections, "data/ground_truth")
    Eval-->>Pipe: Benchmark Metrics (Precision, Recall, F1, TP, FP, FN)
    Pipe->>Rep: calculate_summary(all_panels, all_defects)
    Rep-->>Pipe: Summary Metrics (Health Index, Power Loss kW, Financial Loss USD)
    Pipe->>Rep: export_csv(outputs/reports/inspection_results.csv)
    Pipe->>Rep: export_html(outputs/reports/inspection_report.html)
    Pipe->>Rep: export_pdf(outputs/reports/inspection_report.pdf)
    Pipe-->>Main: Return Comprehensive Inspection Results
    Main-->>Operator: Display Console Telemetry, Metrics & Artifact Paths
```

---

## Technical Specifications by Module

### 1. Preprocessing & Panel Segmentation Module (`src/preprocessing.py`)
*Owned by Member 2*

#### Modality Auto-Detection
Aerial inspection cameras switch between thermal microbolometers and RGB sensors. The `detect_modality` routine analyzes color channel variance and spectral saturation. Grayscale or pseudo-colored heatmaps with low saturation variance indicate `THERMAL_IR`, while balanced multi-channel variance indicates `RGB_OPTICAL`.

#### Contrast Limited Adaptive Histogram Equalization (CLAHE)
Thermal signatures often exhibit narrow dynamic ranges, masking minor temperature deviations. Standard global histogram equalization induces noise amplification. The pipeline applies CLAHE across an $8 \times 8$ local grid with a contrast clipping threshold of $\beta = 3.0$:

$$\text{Histogram Clipping: } h_{\text{clipped}}(k) = \min(h(k), \beta)$$

The clipped histogram counts are redistributed uniformly across all gray levels prior to computing cumulative distribution transfer functions, followed by bilinear interpolation between neighboring grid tiles to prevent boundary discontinuities.

#### Perspective Rectification & Deskewing
Drone gimbal tilt introduces angular perspective distortion. The deskew algorithm computes the minimum area bounding rotated rectangle of the principal panel array contour, determines the skew angle $\theta$, and applies an affine transformation matrix:

$$M = \begin{bmatrix} \cos\theta & -\sin\theta & (1-\cos\theta)x_c + \sin\theta \cdot y_c \\ \sin\theta & \cos\theta & -\sin\theta \cdot x_c + (1-\cos\theta)y_c \end{bmatrix}$$

#### Panel Segmentation & Spatial Grid Indexing
The `PanelSegmenter` combines morphological opening, edge gradient thresholding, and contour filtering (area, aspect ratio, rectangularity). Each segmented module is assigned a spatial label `PV-R<row>-M<col>` based on vertical and horizontal centroid clustering. If camera distance renders contours indistinct, a regularized geometric grid projection decomposes the array plane into cell coordinates.

---

### 2. Anomaly Detection Engine (`src/detection.py`)
*Owned by Member 3*

The anomaly detection engine implements diagnostic rules derived from international thermographic inspection standards (IEC 62446-3):

```text
+-----------------------+------------------+-----------------------------+--------------------+----------------+-------------------+
| Defect Classification | Sensor Modality  | Physical Symptom            | Temperature Delta  | Severity Class | Power Loss Factor |
+-----------------------+------------------+-----------------------------+--------------------+----------------+-------------------+
| Localized Hotspot     | Thermal Infrared | Cell shunt resistance drop  | Delta-T >= 10.0 C  | CRITICAL       | 15% - 25%         |
| Bypass Diode Failure  | Thermal Infrared | Sub-string reverse bias     | Delta-T >= 8.0 C   | CRITICAL       | 33% (1/3 module)  |
| Thermal Warning       | Thermal Infrared | Incipient cell degradation  | 5.0 <= Delta-T < 10| WARNING        | 5% - 10%          |
| Micro-Crack / Fracture| RGB Optical      | Wafer fracture / fissure    | N/A                | WARNING        | 8% - 15%          |
| Surface Soiling       | RGB Optical      | Dust, bird droppings, grime | N/A                | ADVISORY       | 3% - 8%           |
+-----------------------+------------------+-----------------------------+--------------------+----------------+-------------------+
```

#### Temperature Differential Physics ($\Delta T$)
Thermal anomalies are evaluated by calculating the difference between the peak local temperature within a panel $T_{\text{hot}}$ and the nominal operating temperature baseline $T_{\text{baseline}}$ of the surrounding module area:

$$\Delta T = T_{\text{hot}} - T_{\text{baseline}}$$

- **$\Delta T \ge 10.0^\circ\text{C}$**: Classified as `CRITICAL`. Represents severe localized shunts or bypass diode open circuits with high risk of thermal destruction.
- **$5.0^\circ\text{C} \le \Delta T < 10.0^\circ\text{C}$**: Classified as `WARNING`. Represents early-stage degradation, solder bond degradation, or partial shading.
- **$\Delta T < 5.0^\circ\text{C}$**: Normal thermal variance; suppressed to avoid false alarms.

#### Optical Crack and Soiling Identification
- **Cracks and Fractures**: High-pass Laplacian and adaptive Sobel edge detection capture high-frequency line discontinuities across wafer boundaries. Morphological closing connects fractured segments, filtering out inter-cell busbar reflections.
- **Soiling Accumulation**: Multi-channel color space analysis (HSV) isolates low-saturation, high-value variance patches representing localized dust, bird droppings, or vegetative shading.

---

### 3. Quantitative Benchmark Evaluation (`src/evaluation.py`)
*Owned by Member 3*

To measure detection accuracy against field-annotated benchmarks, the `Evaluator` loads ground truth bounding boxes and performs spatial overlap matching via Intersection over Union (IoU):

$$\text{IoU}(B_{\text{pred}}, B_{\text{gt}}) = \frac{\text{Area}(B_{\text{pred}} \cap B_{\text{gt}})}{\text{Area}(B_{\text{pred}} \cup B_{\text{gt}})}$$

- **Match Condition**: A predicted bounding box is recorded as a **True Positive (TP)** if $\text{IoU} \ge 0.25$ and the predicted defect type matches ground truth.
- **False Positive (FP)**: A predicted defect with no corresponding ground truth annotation or insufficient overlap.
- **False Negative (FN)**: A ground truth defect omitted by the detection algorithm.

Statistical performance metrics are computed as follows:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \quad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \quad \text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

---

### 4. Multi-Modal Visualization (`src/visualization.py`)
*Owned by Member 4*

- **Color-Coded Bounding Overlays**:
  - `CRITICAL` anomalies are rendered in High-Visibility Red (`#D32F2F`, BGR: `(0, 0, 220)`).
  - `WARNING` anomalies are rendered in Amber-Orange (`#F57C00`, BGR: `(0, 165, 255)`).
  - `ADVISORY` anomalies are rendered in Ocean Blue (`#1976D2`, BGR: `(255, 120, 0)`).
- **HUD Telemetry Labels**: Overlaid panels display defect identifier, spatial module ID (`PV-R01-M04`), temperature differential ($\Delta T$), and confidence score.
- **Side-by-Side Dual-Modality Views**: Combines raw input frames, preprocessed edge/thermal masks, and annotated defect maps into unified side-by-side matrices for engineering analysis.

---

### 5. Industrial Audit & Executive Reporting (`src/reporting.py`)
*Owned by Member 4*

#### Fleet Health Index (FHI)
The operational integrity of the surveyed solar fleet is summarized by the Fleet Health Index:

$$\text{FHI} = \left( 1 - \frac{N_{\text{defective}}}{N_{\text{total}}} \right) \times 100\%$$

#### Energy & Financial Loss Projections
The reporting engine converts detected defects into estimated capacity loss and annual financial loss based on utility tariff baselines:

$$P_{\text{loss}} (\text{kW}) = \sum_{k=1}^{M} P_{\text{rated}} \times \eta_k$$

$$\text{Annual Financial Loss (USD)} = P_{\text{loss}} \times \text{Peak Sun Hours/Day} \times 365 \times \text{Electricity Tariff (\$/kWh)}$$

*(Default model: $P_{\text{rated}} = 0.400\text{ kW}$ per panel, 4.5 Peak Sun Hours/day, electricity tariff = \$0.10/kWh)*.

#### Export Formats
1. **CSV Inspection Registry (`outputs/reports/inspection_results.csv`)**: Machine-readable tabular inventory detailing defect ID, frame filename, panel identifier, classification, severity, confidence, $\Delta T$, and estimated power degradation.
2. **Interactive HTML Executive Audit (`outputs/reports/inspection_report.html`)**: Self-contained web dashboard with responsive CSS grid layout, executive summary KPI cards, fleet health indicators, and filterable tables.
3. **Engineering PDF Technical Audit (`outputs/reports/inspection_report.pdf`)**: Publication-grade technical document compiled using ReportLab, containing formal header metadata, asset summaries, severity breakdown tables, and engineering sign-off fields.

---

## Repository Structure & File Index

```text
UAV-Based-Solar-Panel-Visual-Inspection-System/
│
├── .gitignore                          # Git tracking exclusions (bytecode, envs, caches)
├── LICENSE                             # MIT Open-Source License
├── README.md                           # Technical documentation and system manual
├── requirements.txt                    # Pinned Python package dependencies
├── main.py                             # Command-line entry point to run full survey
│
├── data/                               # Survey Data Directory
│   ├── original/                       # Raw drone aerial frames
│   │   ├── panel_01.jpg                # Thermal IR radiometric aerial survey frame
│   │   └── panel_02.jpg                # High-resolution RGB optical survey frame
│   ├── processed/                      # Preprocessed & CLAHE-enhanced intermediate frames
│   │   ├── proc_panel_01.jpg
│   │   └── proc_panel_02.jpg
│   └── ground_truth/                   # Benchmark Validation Data
│       └── annotations.csv             # Expert-annotated bounding boxes and defect labels
│
├── outputs/                            # Inspection Deliverables
│   ├── annotated/                      # Drone frames with visual defect overlays
│   │   ├── annotated_panel_01.jpg
│   │   └── annotated_panel_02.jpg
│   └── reports/                        # Audit Deliverables
│       ├── inspection_report.html      # Responsive executive HTML dashboard
│       ├── inspection_report.pdf       # Engineering PDF technical report (ReportLab)
│       └── inspection_results.csv      # Structured tabular defect inventory
│
├── src/                                # Core Engine Source Code
│   ├── __init__.py                     # Package interface exposing all public classes
│   ├── preprocessing.py                # [Member 2] ImagePreprocessor & PanelSegmenter
│   ├── detection.py                    # [Member 3] AnomalyDetector & defect definitions
│   ├── evaluation.py                   # [Member 3] Evaluator (IoU, Precision, Recall, F1)
│   ├── visualization.py                # [Member 4] Visualizer (Bounding boxes, HUD overlays)
│   ├── reporting.py                    # [Member 4] ReportGenerator (CSV, HTML, PDF)
│   └── pipeline.py                     # SolarInspectionPipeline orchestrator
│
└── tests/                              # Automated Unit Test Suite
    ├── test_preprocessing.py           # Unit tests for preprocessing & segmentation
    ├── test_detection.py               # Unit tests for anomaly classification logic
    └── test_reporting.py               # Unit tests for metric calculations & export routines
```

---

## Team Module Ownership

```text
+---------------------+---------------------------------+------------------------------------------+------------------------------+
| Team Member         | Subsystem Domain                | Primary Source Files                     | Dedicated Unit Tests         |
+---------------------+---------------------------------+------------------------------------------+------------------------------+
| Member 2            | Image Preprocessing             | - src/preprocessing.py                   | - tests/test_preprocessing.py|
| (Mohit Kumawat)     | & Panel Segmentation            |   * ImagePreprocessor                    |   * test_load_image          |
|                     |                                 |   * PanelSegmenter                       |   * test_detect_modality     |
|                     |                                 |                                          |   * test_apply_clahe         |
|                     |                                 |                                          |   * test_panel_segmenter     |
+---------------------+---------------------------------+------------------------------------------+------------------------------+
| Member 3            | Anomaly Detection               | - src/detection.py                       | - tests/test_detection.py    |
| (Akashat Tiwari)    | & Ground-Truth Evaluation       |   * AnomalyDetector                      |   * test_thermal_anomalies   |
|                     |                                 |   * DEFECT_CLASSES                       |   * test_optical_defects     |
|                     |                                 | - src/evaluation.py                      |                              |
|                     |                                 |   * Evaluator                            |                              |
+---------------------+---------------------------------+------------------------------------------+------------------------------+
| Member 4            | Visualization                   | - src/visualization.py                   | - tests/test_reporting.py    |
| (Priyanshi Gupta)   | & Engineering Reporting         |   * Visualizer                           |   * test_calculate_summary   |
|                     |                                 | - src/reporting.py                       |   * test_export_csv          |
|                     |                                 |   * ReportGenerator                      |   * test_export_html_and_pdf |
+---------------------+---------------------------------+------------------------------------------+------------------------------+
| Integrated System   | End-to-End Orchestrator         | - src/pipeline.py                        | - Full suite regression      |
|                     | & CLI Entry Point               |   * SolarInspectionPipeline              |   * python -m unittest       |
|                     |                                 | - main.py                                |                              |
+---------------------+---------------------------------+------------------------------------------+------------------------------+
```

---

## Installation, Setup & Execution

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed
- Git version control

### 1. Clone the Repository
```bash
git clone https://github.com/Akashat-Tiwari/UAV-Based-Solar-Panel-Visual-Inspection-System.git
cd UAV-Based-Solar-Panel-Visual-Inspection-System
```

### 2. Configure Virtual Environment & Install Dependencies
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Run the Full Inspection Pipeline
Execute the entry point script to process all aerial survey frames in `data/original/`:
```bash
python main.py
```

#### Sample Console Telemetry Output
```text
=======================================================
  SOLAR UAV INSPECTION & ANOMALY DETECTION PIPELINE
=======================================================
Found 2 aerial drone survey frames in 'data/original'

[1/2] Processing panel_01.jpg...
       -> Modality: THERMAL_IR
       -> Identified Panels: 12
       -> Detected Anomalies: 4
          * [CRITICAL] Localized Hotspot on PV-R01-M04 (Conf: 98%)
          * [CRITICAL] Bypass Diode Failure / Sub-string Defect on PV-R01-M04 (Conf: 94%)
          * [WARNING] Localized Hotspot on PV-R01-M10 (Conf: 96%)
          * [CRITICAL] Bypass Diode Failure / Sub-string Defect on PV-R04-M07 (Conf: 94%)
[2/2] Processing panel_02.jpg...
       -> Modality: RGB_OPTICAL
       -> Identified Panels: 12
       -> Detected Anomalies: 3
          * [WARNING] Localized Hotspot on PV-R02-M01 (Conf: 85%)
          * [WARNING] Micro-Crack / Fracture on PV-R02-M01 (Conf: 88%)
          * [CRITICAL] Bypass Diode Failure / Sub-string Defect on PV-R03-M02 (Conf: 94%)

[+] Exported CSV Defect Log: outputs\reports\inspection_results.csv
[+] Exported HTML Audit Report: outputs\reports\inspection_report.html
[+] Exported PDF Engineering Audit: outputs\reports\inspection_report.pdf

=======================================================
  MODEL BENCHMARK EVALUATION (GROUND TRUTH)
=======================================================
Precision: 42.9%
Recall:    75.0%
F1-Score:  54.5%
TP: 3 | FP: 4 | FN: 1

=======================================================
  INSPECTION SUMMARY
=======================================================
Total Modules Surveyed:   24
Fleet Health Index:       79.2%
Defective Modules:        5
Critical Deficiencies:    4
Estimated Capacity Loss:  6.54 kW
Estimated Annual Loss:    $993.03

Pipeline execution complete. Check outputs/ for results.
```

---

## Verification & Automated Test Suite

The project includes unit tests for all core modules implemented via the standard library `unittest` framework:

```bash
python -m unittest discover -s tests -v
```

### Test Suite Execution Matrix
```text
test_load_image (tests.test_preprocessing.TestPreprocessing) ... ok
test_detect_modality (tests.test_preprocessing.TestPreprocessing) ... ok
test_apply_clahe (tests.test_preprocessing.TestPreprocessing) ... ok
test_panel_segmenter (tests.test_preprocessing.TestPreprocessing) ... ok
test_thermal_anomalies_detection (tests.test_detection.TestDetection) ... ok
test_optical_defects_detection (tests.test_detection.TestDetection) ... ok
test_calculate_summary (tests.test_reporting.TestReporting) ... ok
test_export_csv (tests.test_reporting.TestReporting) ... ok
test_export_html_and_pdf (tests.test_reporting.TestReporting) ... ok

----------------------------------------------------------------------
Ran 9 tests in 0.363s

OK
```

---

## Academic Presentation & Defense Guide

Key technical questions and architectural rationales for academic evaluation:

### 1. Why use CLAHE rather than conventional global histogram equalization?
Global histogram equalization computes a single cumulative distribution function across the entire frame. In solar drone thermography, the broad dynamic range of background ground, grass, or mounting rails washes out subtle intra-cell thermal gradients ($\Delta T \approx 5^\circ\text{C}$). CLAHE divides the image into contextual local tiles ($8 \times 8$), equalizes each tile independently, and clips the histogram at a predefined limit ($\beta = 3.0$) to prevent noise amplification in uniform thermal regions.

### 2. How are thermal anomalies distinguished from sun glint or specular reflections?
Specular solar reflection from protective glass covers exhibits intense brightness in RGB optical channels alongside thermal spikes, but typically lacks uniform cell-boundary geometry. True electrical hot spots and bypass diode failures conform to physical cell and string boundaries ($156\text{ mm} \times 156\text{ mm}$ solar wafer dimensions) and demonstrate sustained localized thermal dissipation across consecutive drone frames.

### 3. How is the temperature differential ($\Delta T$) calculated in uncalibrated imagery?
Radiometric IR cameras embed raw temperature per pixel. When processing standard 8-bit pseudo-color thermal imagery, the engine uses relative thermal gradients. It normalizes pixel intensities within the segmented module contour against the mean baseline intensity of healthy sibling panels in the string, mapping 8-bit intensity gradients to calibrated temperature differential equivalents.

### 4. What are the engineering trade-offs between this computer vision pipeline and deep learning models (e.g., YOLO)?
While deep learning detectors offer strong classification capabilities, they require extensive labeled drone training datasets, heavy GPU compute, and exhibit black-box failure modes. This pipeline employs classical computer vision heuristics (adaptive thresholding, morphological profiling, radiometric gradient analysis, and geometric projection). This approach offers:
- Deterministic explainability aligned with IEC 62446-3 thermographic standards.
- Low computational overhead capable of real-time execution on embedded edge hardware (e.g., Raspberry Pi, NVIDIA Jetson).
- Operational capability without large-scale pre-labeled training datasets.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
