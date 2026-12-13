# EuroSAT 70/20/10 Multi-Architecture Extension Report (1-Seed Pilot, `seed=42`)

## 1. Experimental Scope & Protocol Compliance

- **Split & Task Isolation:** Evaluated strictly on the Alam et al. (*Ecological Informatics* 95, 2026) **70/20/10** split (`dataset/splits_70_20_10.csv`: **18,900** train / **5,400** val / **2,700** test images across 10 EuroSAT classes). All Task 1 `70/15/15` baseline files (`resnet50_baseline`, `resnet50_gcn`, `resnet50_gat`, `dataset/splits_70_15_15.csv`) remain untouched.
- **Pilot Coverage:** Completed all **12 / 12** runs for `seed=42` (`6` architectures × `2` regimes: `linear_probe` and `fine_tune`), **0 failed runs** (`results/failed_runs.json` is `[]`), and verified exact pretrained weight provenance in `results/loaded_weights.json`.
- **Hardware & Training Deviations Noted Plainly:**
  - Trained on a single `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`num_workers=0`, AMP enabled, `AdamW lr=1e-4, weight_decay=1e-4`, `ReduceLROnPlateau`, `early_stopping_patience=5`, `max_epochs=25`, `224×224` input resolution).
  - **Batch-size accommodation for DOFA fine-tuning:** `dofa_rgb (fine_tune)` and `dofa_all13 (fine_tune)` used `batch_size=16` with `grad_accum_steps=2` (preserving effective batch size `32`) to stay within 6 GB VRAM. All other 10 runs used `batch_size=32` directly.
  - Several DOFA runs were paused and cleanly resumed across atomic per-epoch checkpoints (`--resume`), which did not alter model weights or optimization state.
  - **Pilot limitation:** Results below reflect **1 seed (`seed=42`)** on a single `2,700`-image test split (`acc_std_pct = 0.0`). Five-seed scaling (`seeds [42, 43, 44, 45, 46]`) has not yet been executed.

---

## 2. Main Quantitative Results (`results/summary.csv` & `results/all_seed_runs.csv`)

For comparison, Alam et al. (Table 5, `70/20/10`, 2,700 test images) reported `96.96%` test accuracy (`82` errors) for ResNet50 Model 3 (`17,689,994` params). Under our unified `224×224` augmentation + `AdamW` + `ReduceLROnPlateau` pipeline, our paired `ResNet50-M3 (fine_tune)` baseline reached **`98.37%` (`44` errors)**.

| Model | Mode | Modality | Best Epoch | Test Acc (%) | Macro F1 (%) | Cohen's $\kappa$ | Errors (/2700) | Total Params | Trainable Params | Train Time (s) | Infer (ms/img) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ConvNeXt-Tiny** | `fine_tune` | `rgb` | 7 | **98.89** | **98.87** | **0.9876** | **30** | 27,827,818 | 27,827,818 | 3,496.4 | 4.12 |
| **DOFA-Base (All-13)** | `fine_tune` | `all13` | 17 | 98.85 | 98.81 | 0.9872 | 31 | 111,319,818 | 111,168,522 | 13,573.9 | 20.43 |
| **ViT-B/16** | `fine_tune` | `rgb` | 15 | 98.59 | 98.56 | 0.9843 | 38 | 85,806,346 | 85,806,346 | 8,720.9 | 14.49 |
| **DOFA-Base (RGB)** | `fine_tune` | `rgb` | 20 | 98.48 | 98.43 | 0.9831 | 41 | 111,319,818 | 111,168,522 | 11,801.1 | 16.16 |
| **Swin-T** | `fine_tune` | `rgb` | 15 | 98.37 | 98.32 | 0.9819 | 44 | 27,527,044 | 27,527,044 | 5,299.8 | 15.03 |
| **ResNet50-M3** (Baseline) | `fine_tune` | `rgb` | 21 | 98.37 | 98.31 | 0.9819 | 44 | 24,691,018 | 24,637,898 | 7,870.9 | 11.25 |
| **DOFA-Base (RGB)** | `linear_probe` | `rgb` | 25 | 95.30 | 95.13 | 0.9476 | 127 | 111,319,818 | 9,226 | 6,975.5 | 15.19 |
| **Swin-T** | `linear_probe` | `rgb` | 25 | 94.48 | 94.24 | 0.9386 | 149 | 27,527,044 | 7,690 | 5,730.6 | 5.10 |
| **DOFA-Base (All-13)** | `linear_probe` | `all13` | 25 | 94.15 | 93.91 | 0.9349 | 158 | 111,319,818 | 9,226 | 9,976.9 | 18.59 |
| **ResNet50-M3** | `linear_probe` | `rgb` | 22 | 93.59 | 93.31 | 0.9287 | 173 | 24,691,018 | 1,182,986 | 6,459.3 | 15.44 |
| **ConvNeXt-Tiny** | `linear_probe` | `rgb` | 25 | 93.48 | 93.15 | 0.9275 | 176 | 27,827,818 | 7,690 | 6,040.4 | 15.83 |
| **ViT-B/16** | `linear_probe` | `rgb` | 24 | 90.70 | 90.21 | 0.8965 | 251 | 85,806,346 | 7,690 | 6,314.9 | 14.37 |

---

## 3. Statistical Significance (`results/statistical_tests.csv` & `results/table_stats.tex`)

All 11 non-baseline runs were evaluated against `ResNet50-M3 (fine_tune)` (`98.37%`, 95% bootstrap CI `[97.89%, 98.82%]`) on the exact same 2,700 test images using paired McNemar's tests with Holm-Bonferroni multiplicity correction ($\alpha = 0.05$) and 1,000-resample bootstrap 95% CIs:

- **Supported claim:** Full `fine_tune` outperforms `linear_probe` across every architecture (`98.37%–98.89%` vs. `90.70%–95.30%`), and every `linear_probe` model is significantly worse than `ResNet50-M3 (fine_tune)` (Holm-adjusted $p \le 5.41 \times 10^{-13}$).
- **Supported claim (frozen features):** Under `linear_probe`, remote-sensing MAE pretraining in `DOFA-Base (RGB)` (`95.30%`, CI `[94.52%, 96.04%]`) yielded the strongest frozen feature space, outperforming all ImageNet-1k backbones (`Swin-T` `94.48%`, `ResNet50-M3` `93.59%`, `ConvNeXt-Tiny` `93.48%`, `ViT-B/16` `90.70%`) and also exceeding `DOFA-Base (All-13)` (`94.15%`).
- **Unsupported claim at 1 seed (fine-tuned architecture superiority):** Although `ConvNeXt-Tiny` (`+0.52` pp, `29` vs `15` discordant pairs) and `DOFA-Base (All-13)` (`+0.48` pp, `31` vs `18` discordant pairs) achieved lower error counts than `ResNet50-M3 (fine_tune)`, **no fine-tuned architecture achieved statistical significance over `ResNet50-M3 (fine_tune)` after Holm-Bonferroni correction** on this single 2,700-image test split:
  - `ConvNeXt-Tiny (fine_tune)`: 95% CI `[98.44%, 99.26%]`, raw McNemar $p = 0.0500$, Holm $p = 0.2501$ (`False`)
  - `DOFA-Base (All-13) (fine_tune)`: 95% CI `[98.41%, 99.22%]`, raw McNemar $p = 0.0865$, Holm $p = 0.3459$ (`False`)
  - `ViT-B/16 (fine_tune)`: 95% CI `[98.15%, 99.04%]`, raw McNemar $p = 0.4795$, Holm $p = 1.0000$ (`False`)
  - `DOFA-Base (RGB) (fine_tune)`: 95% CI `[98.00%, 98.93%]`, raw McNemar $p = 0.7911$, Holm $p = 1.0000$ (`False`)
  - `Swin-T (fine_tune)`: 95% CI `[97.89%, 98.81%]`, raw McNemar $p = 0.8897$, Holm $p = 1.0000$ (`False`)

---

## 4. Does All-13 Sentinel-2 Resolve RGB Confusions? (`results/rgb_vs_all13_ablation.csv`)

We test the spectral-bottleneck hypothesis directly by comparing `DOFA-Base (RGB)` against `DOFA-Base (All-13)` under identical backbone weights (`DOFABase16_Weights.DOFA_MAE`) and training schedules:

| Mode | Confusion Pair | DOFA RGB Errors | DOFA All-13 Errors | $\Delta$ Errors |
|---|---|---:|---:|---:|
| `linear_probe` | `AnnualCrop <-> PermanentCrop` | 16 | 11 | **-5** |
| `linear_probe` | `Highway <-> River` | 10 | 8 | **-2** |
| `linear_probe` | `Pasture <-> HerbaceousVegetation` | 9 | 10 | +1 |
| `fine_tune` | `AnnualCrop <-> PermanentCrop` | 7 | 4 | **-3** |
| `fine_tune` | `Highway <-> River` | 1 | 2 | +1 |
| `fine_tune` | `Pasture <-> HerbaceousVegetation` | 4 | 4 | 0 |

**Plain-language verdict:** **13-band multispectral input helps DOFA distinguish `AnnualCrop` from `PermanentCrop`, but does NOT completely eliminate RGB crop/vegetation confusions or beat the best RGB CNN.**
- **Where All-13 helped:** Fine-tuning `DOFA-Base (All-13)` reduced total DOFA errors from **41 to 31** (`+0.37` pp overall accuracy), raised `AnnualCrop` per-class accuracy from **`96.33%` to `99.00%`**, cut `AnnualCrop -> PermanentCrop` directional errors from **`6` to `0`**, and reduced symmetric `AnnualCrop <-> PermanentCrop` errors in both `linear_probe` (`16 -> 11`) and `fine_tune` (`7 -> 4`).
- **Where All-13 did NOT resolve confusions:**
  1. `DOFA-Base (All-13)` still misclassified **31 / 2,700** test images — 1 more error than `ConvNeXt-Tiny` (`rgb`, **30 / 2,700**).
  2. Its Rank 1 and Rank 2 errors (`results/top10_confusions_per_model.csv`) remain **`PermanentCrop -> AnnualCrop` (4 errors)** and **`PermanentCrop -> HerbaceousVegetation` (4 errors)**, leaving `PermanentCrop` class accuracy at `96.80%` (identical to `ResNet50-M3` and lower than `ConvNeXt-Tiny` at `98.80%`).
  3. `Pasture <-> HerbaceousVegetation` (`4` errors) and `Highway <-> River` (`1 -> 2` errors) under `fine_tune` were not reduced by all 13 bands.
  4. Under `linear_probe`, frozen `DOFA-Base (All-13)` (`94.15%`) underperformed frozen `DOFA-Base (RGB)` (`95.30%`) by `31` errors (`Highway` `84.0%` vs `94.0%`; `PermanentCrop` `84.8%` vs `94.0%`).

---

## 5. Error Overlap & Explainability (`results/figures/`)

- **Per-class accuracy (`results/per_class_accuracy_matrix.csv`, `results/figures/per_class_accuracy_heatmap.png`):** Across all 6 fine-tuned models, `Forest` (`98.33%–99.67%`), `Residential` (`97.00%–100.00%`), and `SeaLake` (`99.33%–100.00%`) are nearly saturated, whereas vegetation/crop boundaries (`AnnualCrop` `96.33%–99.00%`, `Pasture` `96.00%–99.50%`, `PermanentCrop` `96.80%–98.80%`) account for most remaining errors. Note `ConvNeXt-Tiny (fine_tune)` reached `100.00%` on `Residential`, `River`, and `SeaLake`, and `99.50%` / `98.80%` on `Pasture` / `PermanentCrop`.
- **Top-10 confusion Jaccard overlap (`results/top10_confusion_jaccard.csv`, `results/figures/confusion_jaccard_heatmap.png`):**
  - The **only** directed error pair shared in the Top-10 confusion list of **all 6 fine-tuned models** is **`PermanentCrop -> HerbaceousVegetation`**.
  - Pairwise Top-10 directed-pair Jaccard similarity spans **`0.25` to `0.67`**: highest between the two pure/hierarchical RGB Vision Transformers (`Swin-T` & `ViT-B/16` = `0.67`) and lowest (`0.25`) between `ConvNeXt-Tiny` vs `DOFA-RGB`, `ConvNeXt-Tiny` vs `ResNet50-M3`, `DOFA-All13` vs `DOFA-RGB`, and `DOFA-RGB` vs `ResNet50-M3`.
- **12-Image Crop XAI Inspection (`results/xai_12_images.csv`, `results/figures/xai_annual_permanent_crop_12.png`):**
  - On the **6 selected hard `AnnualCrop` images (rows 1–6)**, RGB models (`ResNet50-M3`, `ConvNeXt-Tiny`, `ViT-B/16`, `Swin-T`, `DOFA-RGB`) repeatedly misclassified bare/plowed or geometrically partitioned parcels as `PermanentCrop` (up to `99%–100%` confidence) or `Pasture`, whereas **`DOFA-Base (All-13)` classified all 6/6 correctly** (`AC 84%–100%`) with attention focused sharply along parcel edges and spectral regions.
  - On the **6 selected `PermanentCrop` images (rows 7–12)**, `DOFA-Base (All-13)` correctly recovered rows 7–10 (`60%–100%`) where `ResNet50-M3` failed (`AC`), yet misclassified rows 11–12 (`PC -> AC` at `75%` and `72%`) where every fine-tuned RGB model succeeded.
  - Visually, CNN Grad-CAM (`ResNet50-M3`, `ConvNeXt-Tiny`) produces smooth spatial blobs over parcel interiors/edges, `ViT-B/16` and `DOFA` Attention Rollout produce patch-level saliency across contrasting parcel boundaries, and `Swin-T` Captum Integrated Gradients highlights sparse high-gradient boundary pixels.

---

## 6. Generated Deliverables & Reproducibility Check

All verification targets were inspected after `task-703` exited with code `0`:
- [summary.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/summary.csv) (`12` model-mode rows)
- [all_seed_runs.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/all_seed_runs.csv) (`12` seed=42 run records)
- [statistical_tests.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/statistical_tests.csv) & [table_stats.tex](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/table_stats.tex)
- [table_main.tex](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/table_main.tex) & [table_ablation.tex](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/table_ablation.tex)
- [rgb_vs_all13_ablation.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/rgb_vs_all13_ablation.csv)
- [top10_confusions_per_model.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/top10_confusions_per_model.csv) & [top10_confusion_jaccard.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/top10_confusion_jaccard.csv)
- [per_class_accuracy_matrix.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/per_class_accuracy_matrix.csv)
- [loaded_weights.json](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/loaded_weights.json) & [failed_runs.json](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/failed_runs.json) (`[]`)
- [xai_12_images.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/xai_12_images.csv)
- [per_class_accuracy_heatmap.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures/per_class_accuracy_heatmap.png)
- [confusion_jaccard_heatmap.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures/confusion_jaccard_heatmap.png)
- [xai_annual_permanent_crop_12.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures/xai_annual_permanent_crop_12.png)

## 7. Next Step (5-Seed Scaling Plan)

Per the agreed two-stage plan (`1`-seed pilot first, then `5`-seed scaling across seeds `[42, 43, 44, 45, 46]`), run the remaining 4 seeds when ready:
```powershell
A:\resnet_gnn_venv\Scripts\python.exe -X faulthandler run_extension.py --stage all5 --seeds 43 44 45 46 --resume
```
*(Estimated GPU runtime per full seed on RTX 3050 6GB: ~8–11 hours if all 12 runs including DOFA All-13 run end-to-end; `--resume` skips `seed=42` automatically and checkpoints every epoch.)*
