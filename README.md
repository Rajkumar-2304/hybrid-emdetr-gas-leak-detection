# Hybrid EM-DETR for Infrared Gas Leak Detection

A physics-informed, end-to-end transformer detector (**Hybrid EM-DETR**) for infrared gas leak plume detection on the **IIG (Industrial Infrared Gas) Dataset**, combining **Hex-DWSP** backbone enhancement, **UMFF** multi-scale feature fusion, **SCASM** adaptive channel suppression, and **LCNR-guided query seeding**, along with an ablation study (`HybridEMDETR_NoSCASM`), comparative detector benchmarks, and a **Streamlit** desktop GUI.

![Hybrid EM-DETR Architecture](architecture_figure.png)

## Repository Structure

```text
.
├── HybridEMDETR/                   # Final proposed model (training, evaluation, plots, GUI engine)
│   ├── configs/config.yaml         # Experiment & hyperparameter configuration (320x320, 300 epochs)
│   ├── data/                       # Dataset loader & LCNR computation/cache
│   ├── models/                     # Backbone, Hex-DWSP, UMFF, SCASM, LCNR Head, Query Seeding, Decoder
│   ├── outputs/                    # Evaluation JSON summaries, training history, plots & visualizations
│   ├── utils/                      # Helper utilities
│   ├── train.py                    # Training script
│   ├── evaluate.py                 # Evaluation script
│   └── gui_engine.py               # Inference engine used by the Streamlit GUI
├── HybridEMDETR_NoSCASM/           # Ablation variant without SCASM channel suppression
│   ├── outputs/                    # Ablation evaluation metrics & comparison plot
│   ├── train.py
│   ├── evaluate.py
│   └── plot_scasm_ablation.py
├── comparative_models/             # Baseline & comparative detector scripts/configs/results
│   ├── configs/
│   ├── datasets/
│   ├── results/
│   ├── scripts/                    # YOLOv8, RT-DETR, DETR, Deformable-DETR, DAB-DETR, Faster R-CNN, FCOS, SSD, Baseline EM-DETR
│   └── utils/
├── app_gui.py                      # Streamlit web GUI for interactive gas leak detection
├── run_gui.py                      # Python launcher for the GUI (port 8501)
├── launch_gui.bat                  # Windows batch launcher for the GUI
├── generate_comprehensive_eval_visualizations.py
└── architecture_figure.png
```

> **Note:** Raw dataset files (`IIGDataset/`), trained model checkpoints (`*.pth`, `*.pt`), and draft manuscripts/presentations are excluded via `.gitignore` (individual `.pth` checkpoints are ~350 MB, exceeding GitHub's 100 MB file limit).

## Key Architecture Components

- **Backbone + Hex-DWSP:** ResNet-50 backbone with Hexagonal Depthwise Separable Projection (`hex_dwsp_rank: 128`, first 2 layers frozen)
- **LCNR Weak Head:** Auxiliary head supervising Local Contrast-to-Noise Ratio (LCNR) maps (`lambda_lcnr: 0.5`)
- **UMFF Neck:** Unified Multi-scale Feature Fusion across pyramid levels
- **SCASM Module:** Adaptive channel suppression (`rho_min: 0.5`, `rho_max: 0.9`, zero additional parameters)
- **LCNR-Guided Query Seeding:** `30` seeded queries out of `100` total object queries
- **Scale-Dedicated Decoder:** `4` decoder layers (`hidden_dim: 256`, `8` attention heads, `ffn_dim: 1024`)

## Verified Results (IIG Test Set — 1,077 Images, 320×320)

From [`HybridEMDETR/outputs/plots/evaluation_summary_metrics.json`](HybridEMDETR/outputs/plots/evaluation_summary_metrics.json) and [`HybridEMDETR_NoSCASM/outputs/evaluation_results_no_scasm.json`](HybridEMDETR_NoSCASM/outputs/evaluation_results_no_scasm.json):

### Peak vs. Final Checkpoint (300 Epochs)

| Checkpoint | Epoch | AP | AP50 | AP75 |
| :--- | :---: | :---: | :---: | :---: |
| Peak | 290 | 15.02% | 47.37% | 4.50% |
| Final | 300 | 14.79% | 46.93% | 4.37% |

### Contrast-Stratified Evaluation (LCNR Tertiles)

| Plume Stratum | LCNR Range | Baseline AP50 | Hybrid EM-DETR AP50 | Gain | Hybrid EM-DETR AP75 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Weak Plumes | `< 0.112` | 1.18% | 35.28% | +29.9× | 2.99% |
| Moderate Plumes | `0.112 – 0.263` | 4.89% | 34.07% | +7.0× | 5.21% |
| Strong Plumes | `> 0.263` | 7.91% | 34.17% | +4.3× | 2.05% |
| **Overall Test** | All | **4.66%** | **47.37%** | **+10.2×** | **4.50%** |

### SCASM Ablation Study

| Variant | AP | AP50 | AP75 | Moderate AP75 | Latency (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid EM-DETR (with SCASM)** | 15.02% | 47.37% | **4.50%** | **5.21%** | 47.34 | 21.1 |
| Hybrid EM-DETR (w/o SCASM) | 15.36% | 48.72% | 3.86% | 3.74% | 44.86 | 22.3 |

SCASM improves localization precision by **+16.6% relative AP75** (and **+39.3% on moderate plumes**) with **+2.48 ms** overhead and **0 additional parameters**.

## Visual Results

| Training Convergence | Physics-Stratified Evaluation |
| :---: | :---: |
| ![Training Error and Convergence](HybridEMDETR/outputs/plots/training_error_and_convergence.png) | ![Physics Stratified Evaluation](HybridEMDETR/outputs/plots/physics_stratified_evaluation.png) |

![Qualitative Multi-Scene Comparison](HybridEMDETR/outputs/plots/Qualitative_multiscene_comparison.png)

## Quick Start

### 1. Configure Paths
Update dataset and checkpoint paths in `HybridEMDETR/configs/config.yaml` (and `comparative_models/configs/`) to match your local IIG dataset directory.

### 2. Train & Evaluate
```bash
# Train final Hybrid EM-DETR
python HybridEMDETR/train.py

# Evaluate
python HybridEMDETR/evaluate.py

# Run ablation (without SCASM)
python HybridEMDETR_NoSCASM/train.py
python HybridEMDETR_NoSCASM/evaluate.py
```

### 3. Launch the Interactive GUI
```bash
python run_gui.py
```
Or on Windows, double-click `launch_gui.bat`. The Streamlit app opens at `http://localhost:8501`.
