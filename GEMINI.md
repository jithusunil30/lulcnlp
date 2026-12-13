# Project Memory & Context (`resnet_gnn_lulc`)

This file preserves project context, architecture decisions, current experiment state, and device-migration notes so Antigravity starts with full context on a new machine.

## 1. Repository & Two-Track Structure
- **Remote:** `https://github.com/jithusunil30/lulcnlp` (`main` branch).
- **Task 1 — ResNet50 + GNN (`70/15/15` EuroSAT RGB):**
  - Entrypoint: `main.py` (`--phase prepare|baseline|gcn|gat|compare|all`, `--resume`)
  - Config: `configs/config.yaml` | Split: `dataset/splits_70_15_15.csv`
  - Models (`src/`): `ResNet50` baseline (`resnet50_baseline.py`), `ResNet50-GCN` (`gcn_model.py`), `ResNet50-GAT` (`gat_model.py`), 14×14→196-node 8-neighborhood spatial grid (`graph_construction.py`).
  - Completed results (`outputs/`, `README.md`): ResNet50 `98.30%`, ResNet50-GCN `98.40%` (best on 70/15/15, 65/4050 errors, ~8.91M params), ResNet50-GAT `98.32%`.
  - **Isolation rule:** Do not overwrite Task 1 `70/15/15` files or `dataset/splits_70_15_15.csv` when running extension experiments.
- **Task 2 — Multi-Architecture & Multispectral Extension (`70/20/10` EuroSAT RGB + All-13):**
  - Entrypoint: `run_extension.py` (`--stage ...`, `--resume`)
  - Config: `configs/config_ext.yaml` | Split: `dataset/splits_70_20_10.csv` (18,900 train / 5,400 val / 2,700 test)
  - Models (`src/ext_*`, `src/models.py`): `ResNet50-M3`, `ConvNeXt-Tiny`, `ViT-B/16`, `Swin-T`, `DOFA-Base (RGB)`, `DOFA-Base (All-13)` under `linear_probe` and `fine_tune`.
  - Completed 1-seed pilot (`seed=42`, 12/12 runs, 0 failures; see `REPORT.md` & `results/`):
    - Top `fine_tune`: `ConvNeXt-Tiny` (`98.89%`, 30/2700 errors) and `DOFA-Base (All-13)` (`98.85%`, 31/2700 errors), vs `ResNet50-M3` (`98.37%`, 44 errors).
    - No fine-tuned model reached Holm-Bonferroni significance over `ResNet50-M3 (fine_tune)` on the single `seed=42` split (`results/statistical_tests.csv`).
    - All-13 bands improved `DOFA` (`41 -> 31` errors; `AnnualCrop -> PermanentCrop` `6 -> 0`) but did not eliminate crop/vegetation confusions or beat RGB `ConvNeXt-Tiny`.
  - **Pending next step:** 5-seed scaling (`seeds [43, 44, 45, 46]`):
    `python -X faulthandler run_extension.py --stage all5 --seeds 43 44 45 46 --resume`

## 2. New-Device Setup Notes
- **Excluded from Git (`.gitignore`):**
  - Model weights (`checkpoints/**/*.pt`, 102–283 MB each) are excluded due to GitHub's 100 MB file limit.
  - `dataset/EuroSAT_RGB.zip` and `dataset/EuroSAT_RGB/` are excluded; run `python main.py --phase prepare` to re-download/verify EuroSAT RGB.
- **Hardcoded `A:/` paths in `configs/config_ext.yaml`:**
  - The original machine stored extension data/caches on drive `A:/` (`A:/datasets`, `A:/datasets/EuroSAT_MS`, `A:/checkpoints_ext`, `A:/model_cache`) and ran with `A:\resnet_gnn_venv\Scripts\python.exe` (Python 3.11, RTX 3050 6GB, `num_workers=0`, AMP enabled, `batch_size=16` + `grad_accum_steps=2` for DOFA fine-tuning).
  - **On a new device**, update `paths:` in `configs/config_ext.yaml` before running `run_extension.py`.
- **Verification & Reporting Standard:**
  - Only report metrics, file paths, and command/test outputs directly observed in repo files (`results/`, `outputs/`, `REPORT.md`).
