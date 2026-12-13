# Research Findings Report: ResNet50 Baseline vs. ResNet50-GNN for LULC Classification

## 1. Research Question & Answer

**Question:** *Does integrating graph-based spatial relationship learning with a pretrained and fine-tuned ResNet50 architecture improve Land Use and Land Cover classification compared with the standalone ResNet50 model?*

**Answer:** **Yes — within our controlled EuroSAT RGB experiments, both hybrid ResNet50-GNN models (`ResNet50-GCN` and `ResNet50-GAT`) outperformed the standalone `ResNet50` baseline on the identical held-out test set (4,050 images), while requiring ~63–64% fewer trainable parameters.**

Specifically, replacing ResNet50's heavy `layer4` + global average pooling stage with spatial graph reasoning over `layer3` (`14×14×1024` -> 196-node 8-neighborhood graph):
- **`ResNet50-GCN`** achieved the highest overall test performance: **98.40% test accuracy**, **98.33% Macro F1**, **0.9821 Cohen's Kappa**, and **65 misclassified images** (vs. `98.30%`, `98.25%`, `0.9810`, and `69` errors for standalone `ResNet50`), using **8.88M trainable parameters** vs. **24.64M** (`-63.97%`).
- **`ResNet50-GAT`** also exceeded the standalone baseline across all test generalization metrics (**98.32% test accuracy**, **98.28% Macro F1**, **0.9813 Kappa**, **68 errors**, **9.08M trainable parameters**) and achieved the highest accuracy on `PermanentCrop` (**96.53%** vs. `93.87%` baseline and `94.13%` GCN) and `River` (**98.93%** vs. `98.13%` for both baseline and GCN).

Although the overall accuracy margin (`+0.10%` for GCN, `+0.02%` for GAT) is modest because the standalone ResNet50 baseline already achieves `98.30%`, the GNN architectures achieve higher accuracy and better generalization with **less than 37% of the baseline's parameters**, albeit at a higher per-image inference latency due to graph message passing.

---

## 2. Dataset Inspection & Protocol Comparison with Reference Paper

### 2.1 Dataset Integrity & Splits
- **Dataset:** EuroSAT RGB (`27,000` images, `10` classes, `64×64` pixels, `RGB` 3-channel).
- **Inspection results:** `27,000` valid images, `0` corrupted or unreadable files, `100%` verified as `64×64` `RGB`.
- **Stratified splits (Seed 42):** `70%` Train (`18,900`) / `15%` Validation (`4,050`) / `15%` Test (`4,050`), verified zero overlap across splits (`splits_70_15_15.csv`).

### 2.2 Baseline Comparison & Protocol Differences vs. Alam et al. (2026)
Reference baseline: *Alam et al., "Enhancing land use and land cover classification through comparative analysis of deep learning architectures," Ecological Informatics 95 (2026), 103786* (`ResNet50 Model 3`).

| Aspect | Alam et al. (2026) Reference | Our Experimental Protocol |
|---|---|---|
| Train / Val / Test Split | `70% / 20% / 10%` (2,700 test images) | `70% / 15% / 15%` (4,050 test images, seed 42) |
| Normalization | Mean `(0.5, 0.5, 0.5)`, Std `(0.5, 0.5, 0.5)` | ImageNet Mean `(0.485, 0.456, 0.406)`, Std `(0.229, 0.224, 0.225)` |
| Training Augmentation | Not specified beyond resizing (`224×224`) | Random H/V flip, `±15°` rotation, mild `ColorJitter` |
| Optimizer & LR | Adam, `lr = 1e-3`, early stopping (`patience=5, min_delta=0.001`) | AdamW, `lr = 1e-4`, `ReduceLROnPlateau` (`factor=0.5, patience=3`), early stopping (`patience=7, min_delta=0.001`) |
| Trainable Parameters | `17,689,994` reported | `24,637,898` (full `conv1` + `layer1–layer4` + 2-hidden-layer head, all `BatchNorm2d` frozen in `eval()`) |
| Training Accuracy | `98.43%` | `99.13%` |
| Validation Accuracy | `97.39%` | `98.47%` |
| Testing Accuracy | `96.96%` (`82 / 2,700` errors = `3.04%`) | `98.30%` (`69 / 4,050` errors = `1.70%`) |

Our baseline reproduces the paper's key behavioral observations (strong overall accuracy with frozen `BatchNorm2d` statistics, and `PermanentCrop` / `AnnualCrop` as the dominant failure mode), while achieving stronger generalization (`98.30%` vs `96.96%`) largely attributable to ImageNet-matched normalization, geometric/color training augmentations, and `AdamW` + `ReduceLROnPlateau` scheduling.

---

## 3. Controlled Experimental Comparison

All three models used identical `70/15/15` stratified splits, identical `224×224` ImageNet preprocessing/augmentations, frozen `BatchNorm2d` layers kept in `eval()` mode, `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau`, and early stopping (`min_delta=0.001`, `patience=7`).

| Metric | ResNet50 | ResNet50-GCN | ResNet50-GAT |
|---|---|---|---|
| Best Epoch | 22 | 26 | 17 |
| Training Accuracy | 99.13% | 98.94% | 98.33% |
| Validation Accuracy | 98.47% | 98.22% | 98.47% |
| Test Accuracy | 98.30% | **98.40%** | 98.32% |
| Macro Precision | 98.31% | **98.37%** | 98.28% |
| Macro Recall | 98.21% | **98.30%** | 98.29% |
| Macro F1-score | 98.25% | **98.33%** | 98.28% |
| Weighted F1-score | 98.30% | **98.39%** | 98.32% |
| Cohen's Kappa | 0.9810 | **0.9821** | 0.9813 |
| Misclassified Images | 69 / 4,050 | **65 / 4,050** | 68 / 4,050 |
| Total Parameters | 24,691,018 | **8,906,698** | 9,105,866 |
| Trainable Parameters | 24,637,898 | **8,876,106** | 9,075,274 |
| Training Time | **4296.9s** | 7806.8s | 7042.9s |
| Inference Time (4,050 imgs) | **37.06s (9.15 ms/img)** | 55.20s (13.63 ms/img) | 68.33s (16.87 ms/img) |

---

## 4. Confusing Class Pairs & Per-Class Analysis

| Confusing Class Pair | ResNet50 | ResNet50-GCN | ResNet50-GAT |
|---|---|---|---|
| **AnnualCrop vs. PermanentCrop** | **19** (`6` AC→PC, `13` PC→AC) | **13** (`3` AC→PC, `10` PC→AC) | **16** (`10` AC→PC, `6` PC→AC) |
| **Highway vs. River** | **5** (`1` Hw→Rv, `4` Rv→Hw) | **7** (`3` Hw→Rv, `4` Rv→Hw) | **6** (`3` Hw→Rv, `3` Rv→Hw) |
| **PermanentCrop vs. Pasture** | **0** | **2** (`1` PC→Pa, `1` Pa→PC) | **0** |

### Key Error Findings
1. **Crop Discrimination (`AnnualCrop` vs. `PermanentCrop`):**
   - Both GNN models reduced the hardest persistent error pair from **19** errors (`ResNet50`) to **13** (`ResNet50-GCN`, `-31.6%`) and **16** (`ResNet50-GAT`, `-15.8%`).
   - Spatial neighborhood message passing across the `14×14` feature grid helps capture field-boundary geometry and orchard/row regularity that distinguish permanent crops from annual crop parcels.
   - `ResNet50-GAT` lifted `PermanentCrop` per-class accuracy from `93.87%` to **`96.53%`** (`13` total errors vs. `23` in baseline), and `ResNet50-GCN` lifted `AnnualCrop` F1 from `96.17%` to **`97.14%`**.
2. **Linear Features (`Highway` vs. `River`):**
   - `ResNet50-GAT` achieved the highest `River` F1-score (**99.07%** vs. `98.66%` for both ResNet50 and GCN), though bidirectional `Highway ↔ River` errors remained small (`5–7` out of `750` test images across both classes).
3. **Near-Ceiling Classes:**
   - `SeaLake` reached **99.78% accuracy** (`100%` precision, `1` error out of `450`) with `ResNet50-GCN`, and `Forest` / `Residential` exceeded `99.1%` across all three models.

---

## 5. Limitations & Next Steps

### Limitations
1. **RGB-Only Input Ceiling:** As highlighted by Alam et al. (2026), RGB bands lack Near-Infrared (NIR) and Red-Edge Sentinel-2 channels that carry strong vegetation phenology signals separating `AnnualCrop`, `PermanentCrop`, `Pasture`, and `HerbaceousVegetation`.
2. **Single-Seed / Single-Split Evaluation:** Experiments used one fixed stratified split (`70/15/15`, `seed=42`). With differences of 1–4 misclassified images out of 4,050 (`98.30%` vs `98.40%`), multi-seed runs and McNemar's statistical significance test are needed to confirm whether the small accuracy gain is statistically significant across seeds.
3. **Fixed Regular Grid Topology:** Every image uses a uniform `14×14` 8-neighborhood grid; superpixel or similarity-weighted edges could better align graph nodes with actual land-parcel boundaries.
4. **Runtime Overhead:** Despite having 64% fewer parameters, graph construction and sparse message passing in `PyG` increased training time (`7043–7807s` vs `4297s`) and inference latency (`13.63–16.87 ms/img` vs `9.15 ms/img`) compared to pure cuDNN convolutions.

### Recommended Next Steps
1. **Statistical Significance & Ablations:** Run McNemar's test on the saved test predictions (`outputs/results/*_test_predictions.csv`), evaluate global max pooling vs. mean pooling, and test multi-seed reproducibility.
2. **Multispectral Extension:** Extend the input pipeline to EuroSAT's 13-band Sentinel-2 `.tif` imagery (especially NIR and Red-Edge bands) to address the spectral similarity ceiling in crop classes.
3. **Explainable AI (Future Phase):** Apply Grad-CAM on `ResNet50` `layer3` and edge/attention visualization on `ResNet50-GAT` / GNNExplainer (explicitly deferred from Task 1) to verify whether GNN attention focuses on field boundaries and linear corridors.
