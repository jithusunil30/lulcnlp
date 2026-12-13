# LULC Classification with ResNet50 and ResNet50-GNN (EuroSAT RGB)

Comparative implementation and evaluation of a fine-tuned **ResNet50** baseline (following Model 3 from *Alam et al., Ecological Informatics 95, 2026*) and two hybrid **ResNet50-GNN** architectures (**ResNet50-GCN** and **ResNet50-GAT**) for Land Use and Land Cover (LULC) classification on the **EuroSAT RGB** dataset.

## Project Structure

```text
resnet_gnn_lulc/
├── dataset/                    # EuroSAT_RGB images and fixed 70/15/15 split CSV
├── checkpoints/
│   ├── resnet50_baseline/      # best_model.pt, history.csv, train_summary.json
│   ├── resnet50_gcn/           # best_model.pt, last_checkpoint.pt, history.csv, train_summary.json
│   └── resnet50_gat/           # best_model.pt, last_checkpoint.pt, history.csv, train_summary.json
├── outputs/
│   ├── plots/                  # 12 evaluation and dataset figures
│   ├── confusion_matrices/     # Per-model confusion matrix CSVs
│   ├── classification_reports/ # Per-model classification reports and per-class metrics
│   └── results/                # Metrics JSONs, test predictions CSVs, comparison tables, findings report
├── src/
│   ├── dataset.py              # Dataset download, integrity inspection, stratified splits, DataLoaders
│   ├── preprocessing.py        # 224x224 resize, ImageNet normalization, training augmentations
│   ├── resnet50_baseline.py    # ResNet50 Model 3 baseline (frozen BatchNorm2d in eval mode)
│   ├── graph_construction.py   # 14x14 -> 196-node spatial grid graph builder (8-neighborhood + self-loops)
│   ├── gcn_model.py            # ResNet50 (layer3) + 2-layer GCNConv + global mean pooling
│   ├── gat_model.py            # ResNet50 (layer3) + 2-layer GATConv (4 heads) + global mean pooling
│   ├── train.py                # Unified training loop (AdamW, ReduceLROnPlateau, early stopping, AMP, resume)
│   ├── evaluate.py             # Test metrics, confusing-pair analysis, inference timing
│   └── visualization.py        # All 12 plots and confusion matrix heatmaps
├── configs/
│   └── config.yaml             # Reproducible hyperparameters and paths
├── requirements.txt
├── main.py
└── README.md
```

## Setup & Installation

1. Create and activate a Python 3.11+ virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install PyTorch (CUDA 12.6 example; adjust for your CUDA/CPU setup) and project dependencies:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
   > **Note (local environment used for experiments):** Experiments ran in `A:\resnet_gnn_venv` (Python 3.11.9, PyTorch `2.14.1+cu126`, Torchvision `0.29.1+cu126`, PyTorch Geometric `2.8.1`) on an NVIDIA GeForce RTX 3050 6GB Laptop GPU.

## Execution

Run phases individually or end-to-end from inside `resnet_gnn_lulc/`:

```bash
# Phase 2: Download, inspect all 27,000 images, create 70/15/15 stratified splits (seed=42)
python main.py --phase prepare

# Phase 3-4: Train and evaluate ResNet50 baseline
python main.py --phase baseline

# Phase 5-6: Train and evaluate ResNet50-GCN
python main.py --phase gcn

# Phase 7: Train and evaluate ResNet50-GAT
python main.py --phase gat

# Resume an interrupted training phase from last_checkpoint.pt
python main.py --phase gcn --resume

# Phase 8-9: Regenerate comparison tables and plots from saved outputs
python main.py --phase compare

# Run all phases sequentially
python main.py --phase all
```

## Experimental Results Summary (70/15/15 Split, 4,050 Test Images)

| Metric | ResNet50 | ResNet50-GCN | ResNet50-GAT |
|---|---|---|---|
| Training Accuracy | 99.13% | 98.94% | 98.33% |
| Validation Accuracy | 98.47% | 98.22% | 98.47% |
| Test Accuracy | 98.30% | **98.40%** | 98.32% |
| Precision (Macro) | 98.31% | **98.37%** | 98.28% |
| Recall (Macro) | 98.21% | **98.30%** | 98.29% |
| Macro F1-score | 98.25% | **98.33%** | 98.28% |
| Weighted F1-score | 98.30% | **98.39%** | 98.32% |
| Cohen's Kappa | 0.9810 | **0.9821** | 0.9813 |
| Misclassified Images | 69 / 4050 | **65 / 4050** | 68 / 4050 |
| Total Parameters | 24,691,018 | **8,906,698** | 9,105,866 |
| Trainable Parameters | 24,637,898 | **8,876,106** | 9,075,274 |
| Training Time | 4296.9s | 7806.8s | 7042.9s |
| Inference Time (4,050 imgs) | 37.06s (9.15 ms/img) | 55.20s (13.63 ms/img) | 68.33s (16.87 ms/img) |

See [outputs/results/research_findings_report.md](outputs/results/research_findings_report.md) for detailed analysis, reference-paper protocol comparison, confusing-pair error breakdown, limitations, and next steps.
