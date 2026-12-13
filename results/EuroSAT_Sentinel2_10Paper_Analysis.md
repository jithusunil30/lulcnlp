# Comparative Research Analysis and Performance Evaluation of EuroSAT and Sentinel-2 Deep Learning Models for Land Use and Land Cover (LULC) Classification

**Prepared for:** MSc Data Science Research Proposal & Journal Manuscript Preparation  
**Tag Legend Used Throughout:**
- `[Reported]` — Value directly extracted from the published article, table, figure, or official metadata/abstract.
- `[Calculated]` — Strictly derived mathematically from reported values (specifically $\text{Error Rate (\%)} = 100 - \text{Test/Overall Accuracy (\%)}$ and parameter sum from published layer table); never estimated or extrapolated.
- `[Measured]` — Direct experimental measurement recorded in this workspace (`resnet_gnn_lulc/`) on an NVIDIA GeForce RTX 3050 6 GB Laptop GPU.
- `Not reported` — Absent from the verified text/tables or inaccessible behind a publisher paywall (`[Paywall-restricted excerpt]`).
- `Pending experiments` — Proposed model variant not yet executed experimentally.

---

## Executive Summary

This report evaluates **10 peer-reviewed research papers (2024–2026)** on Deep Learning for Land Use and Land Cover (LULC) mapping using **EuroSAT** and/or **Sentinel-2** imagery, benchmarked against our proposed model suite (`Custom CNN`, `ResNet50`, `ResNet50 + GCN`, `ResNet50 + GAT`, and optional `ViT + GNN`).

A critical methodological audit reveals that the 10 papers are **not directly rankable by raw accuracy alone** because they span **two distinct computer-vision formulations** and multiple spectral regimes:
1. **Patch-level EuroSAT Image Classification (6 papers: Papers 1, 3, 4, 5, 6, 9):** Three 2025–2026 multispectral (13-band) studies lead published EuroSAT performance—**Paper 3** (*Remote Sensing Applications: Society and Environment*, **Q1**, dual-stream MobileNetV2 + spectral CNN + physics-informed attention) at **98.82% ± 0.08%** (`3.86M` params), **Paper 5** (*Big Earth Data*, **Q2**, `WRN-DSPViT + SE`) at **98.80%** (`3.26M` params), and **Paper 1** (*Scientific Journal of Astana IT University*, not SJR-indexed, `MS-AttNet`) at **98.72% ± 0.21%** (`1.32M` params). Lightweight RGB/transfer-learned CNNs (**Paper 4**, `MobileNetV3`, **97.83%**) substantially outperform a small scratch 4-Conv CNN (**Paper 9**, **88.00%**, `0.157M` params), while **Paper 6** (*IEEE Access*, **Q1**) focuses on Grad-CAM/LIME explainability without exposing a scalar classification accuracy in accessible abstracts/tables.
2. **Regional Pixel-Wise Semantic Segmentation (3 papers + Paper 7's formal tables: Papers 2, 7, 8, 10):** Papers **2** (*Geomatics*, **Q2**, Lahore Sentinel-2 `U-Net++`, **94.28%** OA / `85.19%` mIoU), **8** (*Scientific Reports*, **Q1**, Katpadi multi-year Sentinel-2 `IRUNet + TTA`, **98.21%** OA / `88.96%` IoU), and **10** (*PFG*, **Q1**, Lower Saxony Sentinel-2 time series `Swin + ST-TB`, **73%–79%** mean F1) evaluate pixel-level segmentation over regional scenes rather than EuroSAT classification. Furthermore, full-text verification of **Paper 7** (*PLOS ONE*, **Q1**, `FAttNet`) uncovered an important discrepancy: all formal experimental tables (Tables 1–3) benchmark **GaoFen Image Dataset (GID)** semantic segmentation (**87.26%** OA, **77.03%** mIoU), whereas EuroSAT (`98.57%`) appears only as a single narrative sentence in Section 4.1 without a confusion matrix, split specification, or per-class table.
3. **Reporting & Reproducibility Gap:** **Zero of the 10 published papers** report total end-to-end training wall-clock time (only Paper 2 reports per-epoch time, ~16–22 s/epoch on Tesla P100), and only **3 of 10** report test-time inference latency (Papers 2, 3, 4).
4. **Empirical Workspace Status:** Within our controlled EuroSAT RGB (`70/15/15`, `N = 4,050`, RTX 3050 6 GB) experiments, `ResNet50` achieved **98.30%** (`24.69M` params, `4296.9 s`), `ResNet50 + GCN` achieved **98.40%** (`8.91M` params, `7806.8 s`), and `ResNet50 + GAT` achieved **98.32%** (`9.11M` params, `7042.9 s`). On our separate `70/20/10` (`N = 2,700`) pilot, `ViT-B/16` reached **98.59%** (`85.81M` params), while follow-up 13-band multispectral prototypes (`ConvNeXt-Tiny-ResGCN-MS13`: **99.44%**; `Swin-Base-MS13`: **99.48%**) demonstrate the benefit of combining full 13-band spectral information with spatial-relational heads. `Custom CNN` and `ViT + GNN` remain **Pending experiments**.

---

## 1 & 2. Individual Analysis of All 10 Research Papers

### Paper 1: *Explainable Multispectral Attention Network for Sentinel-2 Agricultural Land Classification* (2026)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Explainable Multispectral Attention Network for Sentinel-2 Agricultural Land Classification |
| **2. Authors & Year** | Azamat Serek, Farida Abdoldina, Yelizaveta Sergeevna Vitulyova, Gleb Tokin, Nurshapagat Shapay, Yan I. Kuchin (2026) |
| **3. Journal Name** | *Scientific Journal of Astana IT University*, Vol. 27(3), pp. 168–186 |
| **4. Journal Ranking (Verified)** | **Not Scopus-indexed / No official SCImago SJR quartile (Q1–Q4: Not ranked)**; DOAJ and Crossref indexed |
| **5. DOI & Publication Link** | `10.37943/dujj6958` — [https://doi.org/10.37943/dujj6958](https://doi.org/10.37943/dujj6958) (OA PDF endpoint timed out during automated fetch) |
| **6. Dataset Used** | EuroSAT (Sentinel-2 L1C/benchmark) |
| **7. Number of Images & Classes** | 27,000 image patches (`64 × 64` px), 10 LULC classes `[Reported]` |
| **8. Spectral Bands Used** | Multispectral — all **13 Sentinel-2 bands** `[Reported]` |
| **9. Deep Learning Architecture** | **MS-AttNet** (compact CNN with Squeeze-and-Excitation [SE] channel attention); compared against ResNet-50 baseline `[Reported]` |
| **10. Pretrained or From Scratch** | Custom compact MS-AttNet trained **from scratch** on 13 bands `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | None for MS-AttNet; ResNet-50 baseline input stem adapted for 13-channel input `[Reported]` |
| **12. Train / Val / Test Split** | Stratified **70% / 15% / 15%** across **5 random seeds** `[Reported]` |
| **13. Optimizer, LR & Batch Size** | Adam optimizer, batch size **64** `[Reported]`; exact learning rate: Not reported |
| **14. Epochs & Hardware** | **60 epochs** with early stopping `[Reported]`; specific GPU/hardware: Not reported |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | Not in abstract/indexed metadata |
| Validation accuracy | Not reported | Not in abstract/indexed metadata |
| **Test accuracy (Overall)** | **98.72% ± 0.21%** (vs. ResNet-50: 97.90%) | `[Reported]` OpenAlex abstract & article summary |
| Training time | Not reported | — |
| Inference time | Not reported (scalar); **~3× faster** than ResNet-50 | `[Reported]` (relative speedup only) |
| **Error rate** | **1.28%** | `[Calculated]: 100 − 98.72` |
| Precision | Not reported individually | — |
| Recall | Not reported individually | — |
| **F1-score (Macro)** | **98.68%** (`0.9868 ± 0.0021`) | `[Reported]` Abstract (plus Mean OvR AUC = `0.9999`) |
| **Parameters** | **1.32 M** (vs. ResNet-50: `23.56 M`, ~18× smaller) | `[Reported]` Abstract |

*Key Notes & Limitations:* Controlled ablations across SE blocks, stage depth, and extra vegetation indices altered accuracy within the 5-seed run variance (`±0.21%`), indicating benchmark saturation on EuroSAT for compact channel-attention CNNs. XAI fidelity was quantified via Grad-CAM deletion/insertion AUC (`0.857 → 0.738` deletion, `0.864 → 0.916` insertion on 300 patches) and SHAP band importance (highlighting Blue, NIR, Green, Red, and SWIR).

---

### Paper 2: *A Comparison of Machine Learning and Deep Learning Architectures with Explainable AI for Mapping Land Cover Using Sentinel-2 Satellite Data* (2026)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | A Comparison of Machine Learning and Deep Learning Architectures with Explainable AI for Mapping Land Cover Using Sentinel-2 Satellite Data |
| **2. Authors & Year** | Muhammad Salman Younas, Muhammad Usman, Muhammad Ali, Roman Volodymyrovych Shults, Muhammad Hashir, Muhammad Bilal, Zubair Nawaz, Md Masudur Rahman (2026) |
| **3. Journal Name** | *Geomatics* (MDPI), Vol. 6, Issue 5, Article 111 (33 pages) |
| **4. Journal Ranking (Verified)** | **Q2** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.3390/geomatics6050111` — [https://doi.org/10.3390/geomatics6050111](https://doi.org/10.3390/geomatics6050111) (Full 33-page OA PDF verified) |
| **6. Dataset Used** | **Regional Sentinel-2 Level-2A** (8 March 2023, tiles T43RDQ & T43SDR, **Greater Lahore District, Pakistan**; ESA WorldCover 2021 labels refined to 2023; **not EuroSAT**) |
| **7. Number of Images & Classes** | **528 non-overlapping `256 × 256` patches** (`34,603,008` pixels total), **6 LULC classes** `[Reported]` (p. 7) |
| **8. Spectral Bands Used** | Ablated across 5 combinations: `4` (RGB+NIR), `6` (+SWIR), `8` (+Red-Edge), **`10` spectral bands** (B2–B8A, B11–B12), and **`14` features** (10 bands + NDVI, NDWI, NDBI, EVI) `[Reported]` (Table 1, p. 6) |
| **9. Deep Learning Architecture** | **U-Net++** (best), U-Net, CNN-BiLSTM, DeepLabV3+ (`ResNet-101` encoder), SegFormer, vs. XGBoost (`XGB`) across 55 scenarios `[Reported]` (Table 2, p. 16) |
| **10. Pretrained or From Scratch** | Both **Scratch** (Glorot uniform) and **ImageNet-pretrained** tested; **best U-Net++ scenario was Scratch** `[Reported]` (Table 2, p. 16) |
| **11. Transfer Learning & Fine-Tuning** | Pretrained encoders adapted via a **non-linear 2-layer `3 × 3` + BN + ReLU multispectral stem** compressing `4–14` bands to 3 channels `[Reported]` (Fig. 3, Section 2.5) |
| **12. Train / Val / Test Split** | **352 train (66.7%) / 98 val (18.6%) / 78 test (14.8%)** via 20 radial `18°` sectors (`70:15:15` sector split) with **500 m (50-pixel) buffered dead-zones** `[Reported]` (Algorithm 1, pp. 7–9) |
| **13. Optimizer, LR & Batch Size** | **Adam**, initial LR **`10⁻⁴`** (`ReduceLROnPlateau` ×0.5), batch size **`8`**, class-weighted Dice loss `[Reported]` (Section 2.7, pp. 13–14) |
| **14. Epochs & Hardware** | Up to **180 epochs** (early stopping patience 15 on Val Macro F1); **NVIDIA Tesla P100 GPU**, TensorFlow/Keras `[Reported]` (Section 2.7, p. 13) |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | — |
| Validation accuracy | Not reported (used only for early stopping) | — |
| **Test accuracy (Overall, OA)** | **94.28%** (U-Net++ Comb. 5 Scratch; mIoU = **85.19%**, Kappa = **91.87%**) | `[Reported]` Table 2, p. 16 (pixel-wise segmentation) |
| Training time (Total) | Not reported; **Per-epoch: ~21.0 s/epoch** (`U-Net++`), ~17.0 s (`U-Net`), ~22.0 s (`CNN-BiLSTM`), ~16.0 s (`DeepLabV3+`, `SegFormer`) | `[Reported]` Table 5, Section 3.6 |
| Inference time | Not reported as ms/patch; **Throughput: ~63 patches/s** (`U-Net++`, ~15.9 ms/patch implied `[Calculated]`) | `[Reported]` Table 5, Section 3.6 |
| **Error rate** | **5.72%** | `[Calculated]: 100 − 94.28` |
| **Precision (Macro, APr)** | **92.10%** | `[Reported]` Table 2, p. 16 |
| **Recall (Macro, AR)** | **91.63%** | `[Reported]` Table 2, p. 16 |
| **F1-score (Macro, mF1)** | **91.86%** | `[Reported]` Table 2, p. 16 |
| **Parameters** | **8.94 M** (`U-Net++`; vs. `31.41 M` U-Net, `36.91 M` DeepLabV3+, `60.49 M` SegFormer, `78.81 M` CNN-BiLSTM) | `[Reported]` Table 5, Section 3.6 |

*Authors' Stated Limitations (Section 4.6, p. 27):* Labels refined from ESA WorldCover rather than independent field annotation; single-spring acquisition limits cross-phenology generalization; single-seed training precluded variance estimation; finite 500 m buffer cannot fully eliminate landscape-scale spatial autocorrelation.

---

### Paper 3: *Dual-stream deep learning with physics-informed attention for multispectral satellite image classification* (2026)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Dual-stream deep learning with physics-informed attention for multispectral satellite image classification |
| **2. Authors & Year** | Nafisa Binte Ghulam Kibria, Hafsa Binte Kibria, Md. Kishor Morol, Tze Hui Liew, Dip Nandi (2026) |
| **3. Journal Name** | *Remote Sensing Applications: Society and Environment* (Elsevier), Vol. 43, Article 102082 |
| **4. Journal Ranking (Verified)** | **Q1** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.1016/j.rsase.2026.102082` — [https://doi.org/10.1016/j.rsase.2026.102082](https://doi.org/10.1016/j.rsase.2026.102082) |
| **6. Dataset Used** | EuroSAT (multispectral Sentinel-2) |
| **7. Number of Images & Classes** | 27,000 images, 10 LULC classes `[Reported]` |
| **8. Spectral Bands Used** | Multispectral — **RGB stream + selected non-visible bands (Red-Edge, NIR, SWIR)** `[Reported]` |
| **9. Deep Learning Architecture** | **Dual-stream framework**: Pretrained **MobileNetV2** (RGB stream) + custom lightweight CNN (RE/NIR/SWIR stream) + **physics-informed band attention** (wavelength-aware weighting & inter-band correlation) `[Reported]` |
| **10. Pretrained or From Scratch** | Hybrid: ImageNet-pretrained MobileNetV2 RGB branch + scratch lightweight multispectral branch `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | Pretrained RGB backbone fused via attention with spectral branch `[Reported]` |
| **12. Train / Val / Test Split** | Not reported in publicly accessible abstract/indexers `[Paywall-restricted excerpt]` |
| **13. Optimizer, LR & Batch Size** | Not reported `[Paywall-restricted excerpt]` |
| **14. Epochs & Hardware** | Not reported `[Paywall-restricted excerpt]` |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | `[Paywall-restricted excerpt]` |
| Validation accuracy | Not reported | `[Paywall-restricted excerpt]` |
| **Test accuracy (Overall)** | **98.82% ± 0.08%** | `[Reported]` ScienceDirect / OpenAlex abstract |
| Training time | Not reported | `[Paywall-restricted excerpt]` |
| **Inference time** | **64.97 ± 0.23 ms** per image | `[Reported]` Abstract |
| **Error rate** | **1.18%** | `[Calculated]: 100 − 98.82` |
| Precision | Not reported (macro scalar unavailable in public excerpt) | `[Paywall-restricted excerpt]` |
| Recall | Not reported (macro scalar unavailable in public excerpt) | `[Paywall-restricted excerpt]` |
| F1-score | Not reported (macro scalar unavailable in public excerpt) | `[Paywall-restricted excerpt]` |
| **Parameters** | **3.86 M** | `[Reported]` Abstract |

---

### Paper 4: *Optimizing land use and land cover classification with deep learning on multi-resolution datasets* (2026)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Optimizing land use and land cover classification with deep learning on multi-resolution datasets |
| **2. Authors & Year** | Alisha Raut, Sagar Tomar (2026) |
| **3. Journal Name** | *Environmental Monitoring and Assessment* (Springer), Vol. 198, Issue 5, Article 542 |
| **4. Journal Ranking (Verified)** | **Q2** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.1007/s10661-026-15391-1` — [https://doi.org/10.1007/s10661-026-15391-1](https://doi.org/10.1007/s10661-026-15391-1); PubMed `PMID 42068382` |
| **6. Dataset Used** | **EuroSAT** (Sentinel-2) and **PatternNet** (high-resolution aerial) |
| **7. Number of Images & Classes** | EuroSAT: 27,000 images, **10 classes**; PatternNet: **38 classes** `[Reported]` (PubMed `PMID 42068382`) |
| **8. Spectral Bands Used** | RGB / standard CNN input (multi-resolution RGB benchmarks inferred; exact EuroSAT band count not specified in PubMed abstract) `[Paywall-restricted excerpt]` |
| **9. Deep Learning Architecture** | **MobileNetV3** (best on EuroSAT), **ResNet34**, and **GoogLeNet** (best on PatternNet) `[Reported]` |
| **10. Pretrained or From Scratch** | Pretrained via **transfer learning** (ablation vs. scratch showed TL contributed +10–13%) `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | Transfer learning + data augmentation (+2–3%) + adaptive learning rate scheduling (+1–2%) `[Reported]` |
| **12. Train / Val / Test Split** | Not reported in accessible PubMed/indexer records `[Paywall-restricted excerpt]` |
| **13. Optimizer, LR & Batch Size** | Adaptive LR scheduling reported; exact optimizer/LR/batch size: Not reported `[Paywall-restricted excerpt]` |
| **14. Epochs & Hardware** | GPU training indicated; exact epoch count & GPU model: Not reported `[Paywall-restricted excerpt]` |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | `[Paywall-restricted excerpt]` |
| Validation accuracy | Not reported | `[Paywall-restricted excerpt]` |
| **Test accuracy (Overall, EuroSAT)** | **97.83%** (MobileNetV3; ResNet34 = `97.56%`, GoogLeNet = `97.36%`) | `[Reported]` PubMed abstract `PMID 42068382` (Note: PatternNet = `99.58%` GoogLeNet, `99.23%` MobileNetV3) |
| Training time | Not reported | `[Paywall-restricted excerpt]` |
| **Inference time** | **18.3 ms** (MobileNetV3 on EuroSAT; ResNet34 = `35.4 ms`) | `[Reported]` Indexed ResearchGate excerpt |
| **Error rate** | **2.17%** | `[Calculated]: 100 − 97.83` |
| Precision | Not reported in accessible abstract/excerpts | `[Paywall-restricted excerpt]` |
| Recall | Not reported in accessible abstract/excerpts | `[Paywall-restricted excerpt]` |
| F1-score | Not reported in accessible abstract/excerpts | `[Paywall-restricted excerpt]` |
| Parameters | Not reported | `[Paywall-restricted excerpt]` |

---

### Paper 5: *Hybrid WideResNet-Dual Spatial Embedding Vision Transformer with SE blocks: a high-accuracy model for Land Use and Land Cover classification in remote sensing* (2025)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Hybrid WideResNet-Dual Spatial Embedding Vision Transformer with SE blocks: a high-accuracy model for Land Use and Land Cover classification in remote sensing |
| **2. Authors & Year** | Ijaz Hussain, Wei Chen, Yasir Iqbal, Anjum Iqbal, Si-Liang Li (2025; print Vol. 10(1), pp. 525–564, 2026) |
| **3. Journal Name** | *Big Earth Data* (Taylor & Francis) |
| **4. Journal Ranking (Verified)** | **Q2** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.1080/20964471.2025.2587987` — [https://doi.org/10.1080/20964471.2025.2587987](https://doi.org/10.1080/20964471.2025.2587987) (publisher host returned HTTP 403) |
| **6. Dataset Used** | **EuroSAT Multispectral** (plus Houston 2013 & DeepGlobe benchmarks) |
| **7. Number of Images & Classes** | EuroSAT: 27,000 images, 10 classes `[Reported]` |
| **8. Spectral Bands Used** | Multispectral — **13 Sentinel-2 bands** `[Reported]` |
| **9. Deep Learning Architecture** | **WRN-DSPViT**: Wide Residual Network + Squeeze-and-Excitation (SE) blocks + Dual Spatial Positional Embedding Vision Transformer + attention pooling `[Reported]` |
| **10. Pretrained or From Scratch** | Custom hybrid architecture; initialization details beyond hyperparameters: Not reported `[Paywall-restricted excerpt]` |
| **11. Transfer Learning & Fine-Tuning** | Not reported in accessible excerpts |
| **12. Train / Val / Test Split** | **80% train / 10% validation / 10% test** `[Reported]` |
| **13. Optimizer, LR & Batch Size** | **Adam**, initial LR **`0.001`** (exponential decay `γ = 0.1` every 20 epochs), batch size **`32`** `[Reported]` |
| **14. Epochs & Hardware** | **30 epochs** `[Reported]`; Hardware/GPU: Not reported |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | — |
| Validation accuracy | Not reported | — |
| **Test accuracy (Overall, EuroSAT)** | **98.80%** | `[Reported]` Abstract / indexed summary |
| Training time | Not reported | — |
| Inference time | Not reported | — |
| **Error rate** | **1.20%** | `[Calculated]: 100 − 98.80` |
| Precision | Not reported (macro); *Annual Crop* class example = `97.53%` | `[Reported]` partial class excerpt |
| Recall | Not reported (macro); *Annual Crop* class example = `99.26%` | `[Reported]` partial class excerpt |
| F1-score | Not reported (macro); *Annual Crop* class example = `98.26%` | `[Reported]` partial class excerpt |
| **Parameters** | **3.26 M** (`201.68 MFLOPS`) | `[Reported]` Abstract |

---

### Paper 6: *Toward Explainable AI in Satellite Imagery: A ResNet-50-Based Study on EuroSAT Classification* (2025)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Toward Explainable AI in Satellite Imagery: A ResNet-50-Based Study on EuroSAT Classification |
| **2. Authors & Year** | Gundla Karunasri, Sheshikala Martha, Asisa Kumar Panigrahy (2025) |
| **3. Journal Name** | *IEEE Access*, Vol. 13, pp. 165900–165908 |
| **4. Journal Ranking (Verified)** | **Q1** (SCImago SJR ~0.884) |
| **5. DOI & Publication Link** | `10.1109/ACCESS.2025.3612014` — [https://doi.org/10.1109/access.2025.3612014](https://doi.org/10.1109/access.2025.3612014) |
| **6. Dataset Used** | EuroSAT (Sentinel-2 benchmark) |
| **7. Number of Images & Classes** | 27,000 images across 10 classes; detailed XAI analysis conducted on 20 representative samples `[Reported]` |
| **8. Spectral Bands Used** | RGB (standard pretrained ResNet-50 input inferred from architecture; exact channel detail not in abstract) `[Unverified excerpt]` |
| **9. Deep Learning Architecture** | **ResNet-50** + post-hoc XAI (**Grad-CAM** and **LIME**) `[Reported]` |
| **10. Pretrained or From Scratch** | **Pretrained** ResNet-50 `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | Pretrained backbone applied to EuroSAT LULC `[Reported]`; fine-tuning schedule: Not reported |
| **12. Train / Val / Test Split** | Not reported in accessible IEEE/indexer abstracts |
| **13. Optimizer, LR & Batch Size** | Not reported in accessible excerpts |
| **14. Epochs & Hardware** | Not reported in accessible excerpts |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | — |
| Validation accuracy | Not reported | — |
| Test accuracy | Not reported in accessible abstract/tables summary | Study Tables 1–3 report XAI metrics (IoU, Faithfulness, Localization Error, runtime) |
| Training time | Not reported | — |
| Inference time | Not reported (Table 3 reports XAI explanation runtime, not classifier latency) | — |
| Error rate | Not reported (cannot calculate without verified Test Accuracy) | — |
| Precision | Not reported | — |
| Recall | Not reported | — |
| F1-score | Not reported | — |
| Parameters | Not reported in paper summary (standard ResNet-50 ≈ 23.5–25.6 M) | — |

---

### Paper 7: *Class-aware feature attention-based semantic segmentation on hyperspectral images* (2025)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Class-aware feature attention-based semantic segmentation on hyperspectral images |
| **2. Authors & Year** | S. Prabu, Venkatesan Rudhrakoti, Tai-hoon Kim, G. Megala, Swarnalatha Purushotham, Ravikumar Chinthaginjala, Irfan Ahmad, Ashok Kumar (2025) |
| **3. Journal Name** | *PLOS ONE*, Vol. 20(2), e0309997 (15 pages) |
| **4. Journal Ranking (Verified)** | **Q1** (SCImago SJR ~0.726; note WoS JCR Multidisciplinary Sciences is ~Q2) |
| **5. DOI & Publication Link** | `10.1371/journal.pone.0309997` — [https://doi.org/10.1371/journal.pone.0309997](https://doi.org/10.1371/journal.pone.0309997) (Full XML & 15-page PDF `PMC11793730` verified) |
| **6. Dataset Used** | **GaoFen Image Dataset (GID)** (primary Tables 1–3, Fig. 4) + **EuroSAT** (prose claim only in Section 4.1) + UC Merced mentioned `[Reported]` (pp. 3, 7–11) |
| **7. Number of Images & Classes** | **GID:** 30,000 multi-scale patches + 150 GF-2 images, **14 classes** (Table 1, 512 × 512 px); **EuroSAT:** 27,000 images, **10 classes** `[Reported]` (p. 7) |
| **8. Spectral Bands Used** | EuroSAT cited with 13 Sentinel-2 bands; GID semantic segmentation `512 × 512` multispectral/hyperspectral patches `[Reported]` (p. 7) |
| **9. Deep Learning Architecture** | **FAttNet** (upgraded DeepLabv3+ FCN encoder-decoder with Class-Aware Feature Attention + Spatial Pyramid Attention at dilations 3, 6, 12) `[Reported]` (pp. 4–6) |
| **10. Pretrained or From Scratch** | Residual FCN backbone (output stride 16); exact weight initialization not explicitly stated `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | Dropout, L2 regularization, GPU-synchronized BatchNorm, early stopping `[Reported]` (p. 7) |
| **12. Train / Val / Test Split** | **70% train / 30% validation** reported in Section 4.2 (written as *"70K images... and 30% of total images"*) `[Reported]` (p. 7); EuroSAT split: Not reported |
| **13. Optimizer, LR & Batch Size** | **Adam**, LR **`0.0005`**, batch size **`16`**, momentum `0.9`, decay `0.005` (`LR₀ = 0.02` in poly formula) `[Reported]` (Table 1, p. 8) |
| **14. Epochs & Hardware** | **16 epochs** in Table 1 (`150k iterations` / `max_itr = 150` in prose); **NVIDIA GeForce GTX 1650 GPU**, Intel Core i7 @ 3.00 GHz, Linux (`TensorFlow 2.5` stated in Section 4, `PyTorch` stated in Section 4.2) `[Reported]` (pp. 7–8) |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported (scalar; plotted in Fig. 4) | — |
| Validation accuracy | Not reported (scalar; plotted in Fig. 4) | — |
| **Test / Overall Accuracy** | **GID Seg. (Table 3): 87.26%** (`mIoU = 77.03%` abstract/conclusion, `77.30%` Table 2 prose); **EuroSAT (prose-only, Section 4.1): 98.57%** | `[Reported]` Table 3 & p. 7 (Critical audit: no EuroSAT table, split, or P/R/F1 provided) |
| Training time | Not reported | — |
| Inference time | Not reported | — |
| **Error rate** | **GID: 12.74%**; **EuroSAT (prose): 1.43%** | `[Calculated]: 100 − 87.26` and `100 − 98.57` |
| Precision | Not reported | — |
| Recall | Not reported | — |
| F1-score | Not reported | — |
| Parameters | Not reported | — |

*Critical Audit & Limitations (Section 5, p. 11):* Authors note sensitivity to attention hyperparameters and increased computational overhead from class-aware attention. Reviewers should also note internal manuscript inconsistencies (`TensorFlow 2.5` vs. `PyTorch`, `77.03%` vs. `77.30%` GID mIoU, `16` epochs vs. `150k` iterations, and absence of an experimental table substantiating the `98.57%` EuroSAT figure).

---

### Paper 8: *Land use classification using multi-year Sentinel-2 images with deep learning ensemble network* (2025)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Land use classification using multi-year Sentinel-2 images with deep learning ensemble network |
| **2. Authors & Year** | J. Jagannathan, M. Thanjai Vadivel, C. Divya (2025) |
| **3. Journal Name** | *Scientific Reports* (Nature Portfolio), Vol. 15(1), Article 29047 |
| **4. Journal Ranking (Verified)** | **Q1** (SCImago SJR ~0.893) |
| **5. DOI & Publication Link** | `10.1038/s41598-025-12512-7` — [https://doi.org/10.1038/s41598-025-12512-7](https://doi.org/10.1038/s41598-025-12512-7) (`PMC12334696` full XML verified) |
| **6. Dataset Used** | **Regional Multi-Year Sentinel-2A/2B** (2017–2024 peak season Mar–May, **Katpadi region, Vellore, Tamil Nadu, India** via NRSC-Bhuvan & GEE; **not EuroSAT**) |
| **7. Number of Images & Classes** | **26,000+ labelled `256 × 256` patches**, **8 categories** in Table 1 (`Urban, Vegetation, Waterbody, Agriculture, Barren, Forest, Road, Others`; narrative also references ESA 10-class schema) `[Reported]` (Table 1) |
| **8. Spectral Bands Used** | Input shape **`256 × 256 × 3`** (RGB / ImageNet-compatible 3-channel tiles, after Sentinel-2 feature processing) `[Reported]` |
| **9. Deep Learning Architecture** | **IRUNet + TTA**: InceptionResNetV2 encoder + UNet decoder + skip connections + bottleneck multi-level fusion + Test-Time Augmentation (H/V flips) `[Reported]` |
| **10. Pretrained or From Scratch** | **Pretrained** InceptionResNetV2 on **ImageNet** `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | Cross-domain ImageNet encoder initialization + end-to-end decoder fine-tuning `[Reported]` |
| **12. Train / Val / Test Split** | Divided into train, validation, and test subsets; exact split percentage: Not reported `[Reported]` |
| **13. Optimizer, LR & Batch Size** | Table 2: **Nadam**, LR `1 × 10⁻⁵`, momentum `0.9`, BCE, batch size **`16`** (Note: prose block also lists **Adam** LR `1e-4`, Dice + Categorical CE) `[Reported]` (Table 2) |
| **14. Epochs & Hardware** | **150 epochs**, TensorFlow/Keras backend `[Reported]`; GPU/hardware: Not reported |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | `>98%` (prose reference to training/val plot; exact scalar: Not reported) | `[Reported]` |
| Validation accuracy | Not reported | — |
| **Test accuracy (OA)** | **98.21%** (`IRUNet + TTA`; baseline `IRUNet` = `94.90%`, `ResUNet+TTA` = `95.01%`, `UNet` = `93.92%`) | `[Reported]` Table 3 |
| Training time | Not reported | — |
| Inference time | Not reported | — |
| **Error rate** | **1.79%** | `[Calculated]: 100 − 98.21` |
| **Precision** | **94.71%** | `[Reported]` Table 3 & text |
| **Recall** | **89.19%** | `[Reported]` Table 3 & text |
| **F1-score** | **91.85%** (`DSC = 88.96%`, `IoU = 88.96%`, `Kappa = 0.872`) | `[Reported]` text following Table 3 |
| **Parameters** | **28.86 M** (`28,864,481` trainable params; vs. `1.05 M` ResUNet, `14.33 M` UNet) | `[Reported]` Table 2 |

*Authors' Stated Limitations:* Validation is geographically restricted to Katpadi due to lack of external ground truth; treats multi-year acquisitions as independent frames without explicit temporal sequence modeling (ConvLSTM/TCN left for future work). Note also internal minor discrepancies between Table 3 values (`98.21%`) and surrounding prose paragraphs (`89.19%` / `96.91%`).

---

### Paper 9: *Development of a convolutional neural network to accurately detect land use and land cover* (2024)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Development of a convolutional neural network to accurately detect land use and land cover |
| **2. Authors & Year** | Carolina Acuña-Alonso, Mario García-Ontiyuelo, Diego Barba-Barragáns, Xana Álvarez (2024) |
| **3. Journal Name** | *MethodsX* (Elsevier), Vol. 12, Article 102719 |
| **4. Journal Ranking (Verified)** | **Q2 (2024) / Q1 (2025)** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.1016/j.mex.2024.102719` — [https://doi.org/10.1016/j.mex.2024.102719](https://doi.org/10.1016/j.mex.2024.102719) (`PMC11041907` full XML verified) |
| **6. Dataset Used** | **EuroSAT** (quantitative train/test) + qualitative inference on Sentinel-2 & **PNOA** aerial imagery (Serra do Cando, Galicia, Spain) `[Reported]` |
| **7. Number of Images & Classes** | EuroSAT: **27,000 images**, **10 classes** `[Reported]` (Table 1) |
| **8. Spectral Bands Used** | **RGB** (`64 × 64 × 3`) `[Reported]` (Table 2) |
| **9. Deep Learning Architecture** | Custom **14-layer sequential CNN** (Rescaling, Data Augmentation, 4 × [Conv2D (8,16,32,64) + MaxPool], Dropout, Flatten, Dense 128, Dense 10) `[Reported]` (Table 2) |
| **10. Pretrained or From Scratch** | Trained **from scratch** `[Reported]` |
| **11. Transfer Learning & Fine-Tuning** | None (no pretraining); on-the-fly random rotation, pan, and zoom data augmentation `[Reported]` |
| **12. Train / Val / Test Split** | 85% train+val (`80%` train / `20%` val → effective **68% / 17%**) and **15% test** (`4,050` images in text; `4,096` in Fig. 5 caption) `[Reported]` |
| **13. Optimizer, LR & Batch Size** | **Adam**, Sparse Categorical Crossentropy `[Reported]`; LR & batch size: Not reported |
| **14. Epochs & Hardware** | **50 epochs**, Python 3.10.9 / TensorFlow `[Reported]`; GPU/hardware: Not reported |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| **Training accuracy** | **91%** | `[Reported]` Abstract & Method Validation (Fig. 6) |
| Validation accuracy | Not reported (scalar; curve in Fig. 6) | — |
| **Test accuracy** | **88%** | `[Reported]` Abstract & Method Validation (4,050-image EuroSAT test split) |
| Training time | Not reported | — |
| Inference time | Not reported | — |
| **Error rate** | **12.00%** | `[Calculated]: 100 − 88` |
| Precision | Not reported | — |
| Recall | Not reported | — |
| F1-score | Not reported | — |
| **Parameters** | **0.157 M** (`157,018` parameters) | `[Calculated]` sum of Table 2 layer counts (`224 + 1168 + 4640 + 18496 + 131200 + 1290`) |

*Authors' Stated Limitations:* Sensitive to EuroSAT training distribution mismatch on unseen fragmented landscapes (Galician low-density single-family residential confused with industrial/herbaceous vegetation; narrow 1–2 lane roads confused with rivers); requires cloud-free optical imagery (SAR/LiDAR needed otherwise); higher spatial/spectral resolution increases architecture parameter requirements.

---

### Paper 10: *Transformer models for Land Cover Classification with Satellite Image Time Series* (2024)

| Field (Section 1) | Extracted Information |
|---|---|
| **1. Complete Paper Title** | Transformer models for Land Cover Classification with Satellite Image Time Series |
| **2. Authors & Year** | Mirjana Voelsen, Franz Rottensteiner, Christian Heipke (2024) |
| **3. Journal Name** | *PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science* (Springer), Vol. 92(5), pp. 547–568 |
| **4. Journal Ranking (Verified)** | **Q1** (SCImago Journal Rank / Scopus) |
| **5. DOI & Publication Link** | `10.1007/s41064-024-00299-7` — [https://doi.org/10.1007/s41064-024-00299-7](https://doi.org/10.1007/s41064-024-00299-7) |
| **6. Dataset Used** | **Regional Multi-Temporal Sentinel-2 SITS** (**Lower Saxony, Germany**; pixel-wise semantic segmentation; **not EuroSAT**) `[Reported]` |
| **7. Number of Images & Classes** | Multi-temporal patch sequences over Lower Saxony `[Reported]`; exact patch count & class count: Not reported in accessible summaries |
| **8. Spectral Bands Used** | Multispectral Sentinel-2 SITS `[Reported]`; exact subset used: Not reported in accessible excerpts |
| **9. Deep Learning Architecture** | Extended **Swin Transformer** with **Spatio-Temporal Transformer Block (ST-TB)** + parallel convolutional spatial stream & temporal weighting in skip connections `[Reported]` |
| **10. Pretrained or From Scratch** | Adapted spatio-temporal Swin Transformer `[Paywall-restricted excerpt]` |
| **11. Transfer Learning & Fine-Tuning** | Learning-rate decay (`×0.7` on 10-epoch validation plateau) `[Reported]` |
| **12. Train / Val / Test Split** | Geographic tiles / regional test subsets in Lower Saxony `[Reported]`; exact ratios: Not reported |
| **13. Optimizer, LR & Batch Size** | Not reported in accessible excerpts |
| **14. Epochs & Hardware** | Not reported in accessible excerpts |

| Metric (Section 2) | Value | Status / Citation |
|---|---|---|
| Training accuracy | Not reported | — |
| Validation accuracy | Not reported | — |
| Test accuracy (OA) | Not reported in accessible summaries | — |
| Training time | Not reported | — |
| Inference time | Not reported | — |
| Error rate | Not reported (OA unavailable) | — |
| Precision | Not reported | — |
| Recall | Not reported | — |
| **F1-score (Mean F1)** | **73%–79%** (`+1.8%` over Swin without ST-TB; `+1.6%` to `+2.1%` over FCN baseline) | `[Reported]` Repository & abstract summaries (Tables 2–6 behind Springer HTML/PDF gate) |
| Parameters | Not reported | — |

---

## 3. Architectural Analysis of Proposed Experimental Models

Our research evaluates five core model families on EuroSAT (`64 × 64` Sentinel-2 patches), combining standard convolutional backbones, hierarchical graph neural network (GNN) spatial-reasoning heads, and Vision Transformers:

1. **Custom CNN (`Pending experiments`):**  
   Designed as an interpretable, lightweight baseline trained **from scratch** on `64 × 64` EuroSAT patches (comparable to Paper 9's 4-block CNN but upgraded with Batch Normalization, Global Average Pooling instead of parameter-heavy dense flattening, and optional Squeeze-and-Excitation blocks). It isolates the contribution of ImageNet pretraining and inductive architectural depth relative to Paper 9 (`88.00%`) and MS-AttNet (`98.72%`).

2. **ResNet50 (`[Measured]`: `98.30%` Test Accuracy on `70/15/15` RGB):**  
   Uses deep 50-layer residual bottleneck blocks (`conv1` → `layer1–4`, `24.69M` total / `24.64M` trainable params) pretrained on ImageNet-1K and fine-tuned on upsampled `224 × 224` EuroSAT RGB images (`2048`-dim global average pooled representation → linear classifier). Residual identity shortcuts mitigate vanishing gradients, yet global average pooling (GAP) discards explicit spatial topology between distinct land-cover regions inside a scene.

3. **ResNet50 + GCN (`[Measured]`: `98.40%` Test Accuracy on `70/15/15` RGB):**  
   Bridges local CNN feature extraction with explicit **spatial-relational graph learning**:
   - *Feature Extraction:* A truncated/pruned ResNet50 backbone (`8.91M` total params) preserves the `7 × 7` spatial feature map ($N = 49$ patch nodes) rather than collapsing immediately via GAP.
   - *Graph Construction:* Each spatial cell $i \in \{1,\dots,49\}$ becomes a graph node $\mathbf{h}_i^{(0)} \in \mathbb{R}^d$, connected via undirected edges $(i,j) \in \mathcal{E}$ encoding 8-connected spatial adjacency and/or $k$-NN feature similarity.
   - *GCN Aggregation:* Stacked Graph Convolutional layers apply normalized symmetric message passing,
     $$\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right),$$
     smoothing compatible local patch embeddings across neighboring agricultural parcels, riverbanks, or road corridors before global graph readout and LULC classification.

4. **ResNet50 + GAT (`[Measured]`: `98.32%` Test Accuracy on `70/15/15` RGB):**  
   Replaces uniform normalized graph averaging with **Graph Attention Networks (GAT)** over the same spatial node graph:
   $$\alpha_{ij} = \frac{\exp\!\left(\text{LeakyReLU}\!\left(\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j]\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\!\left(\text{LeakyReLU}\!\left(\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_k]\right)\right)}.$$
   Multi-head attention weights $\alpha_{ij}$ dynamically emphasize informative neighbors (e.g., separating narrow `River` meanders from surrounding `HerbaceousVegetation` or contrasting `PermanentCrop` canopy rows against `Pasture`) while down-weighting cluttered border patches (`9.11M` total params).

5. **ViT + GNN (`Pending experiments`; standalone `ViT-B/16` `[Measured]` at `98.59%` on `70/20/10` RGB):**  
   Optional extension replacing CNN local stems with `16 × 16` patch tokens from a Vision Transformer (`ViT-B/16`, `85.81M` params), projecting post-encoder patch tokens into a learnable $k$-NN + spatial graph processed by GCN/GAT before classification. Whereas vanilla ViT applies dense all-to-all $O(N^2)$ attention with weak local inductive bias, a `ViT + GNN` hybrid is hypothesized to regularize spatial token neighborhoods on small/medium remote sensing datasets. *(Note: standalone `ViT-B/16` fine-tuning already measured `98.59%`; additionally, our follow-up 13-band residual GNN prototype `ConvNeXt-Tiny-ResGCN-MS13` achieved `99.44%` with 8× TTA on `70/20/10`.)*

---

## 4. Comprehensive Comparative Performance Table

To preserve strict scientific comparability, **Table 4A** lists all 10 published papers alongside all 5 proposed core models from Section 3 (clearly separating published results, locally measured runs, and `Pending experiments`), followed by **Table 4B** summarizing our additional `70/20/10` workspace pilot and 13-band follow-up models for complete transparency.

### Table 4A: Master Comparison (10 Published Papers vs. Core Proposed Models)

| Paper / Model | Dataset | Architecture | Test Accuracy | Error Rate | Training Time | Precision | Recall | F1-score |
|---|---|---|---|---|---|---|---|---|
| **Paper 1** (Serek et al., 2026) | EuroSAT MS (13-band, 70/15/15, 5 seeds) | MS-AttNet (`1.32 M`) | **98.72% ± 0.21%** `[Rep.]` | **1.28%** `[Calc.]` | Not reported | Not reported | Not reported | **98.68%** `[Rep.]` |
| **Paper 2** (Younas et al., 2026) | Lahore S2 Seg (10 bands + 4 indices, 528 patches) | U-Net++ (`8.94 M`, Scratch) | **94.28%** `[Rep., OA Seg.]` | **5.72%** `[Calc.]` | Not reported (`~21.0 s/ep`) `[Rep.]` | **92.10%** `[Rep.]` | **91.63%** `[Rep.]` | **91.86%** `[Rep.]` |
| **Paper 3** (Kibria et al., 2026) | EuroSAT MS (RGB + RE/NIR/SWIR) | Dual-Stream MobileNetV2 + PhyAtt (`3.86 M`) | **98.82% ± 0.08%** `[Rep.]` | **1.18%** `[Calc.]` | Not reported (`64.97 ms` inf.) | Not reported | Not reported | Not reported |
| **Paper 4** (Raut & Tomar, 2026) | EuroSAT (10 classes; + PatternNet) | MobileNetV3 (Transfer Learning) | **97.83%** `[Rep.]` | **2.17%** `[Calc.]` | Not reported (`18.3 ms` inf.) | Not reported | Not reported | Not reported |
| **Paper 5** (Hussain et al., 2025) | EuroSAT MS (13-band, 80/10/10) | WRN-DSPViT + SE (`3.26 M`) | **98.80%** `[Rep.]` | **1.20%** `[Calc.]` | Not reported | Not reported* | Not reported* | Not reported* |
| **Paper 6** (Karunasri et al., 2025) | EuroSAT (10 classes, XAI focus) | Pretrained ResNet-50 + Grad-CAM/LIME | Not reported | Not reported | Not reported | Not reported | Not reported | Not reported |
| **Paper 7** (Prabu et al., 2025) | GID Seg (14 cls) / EuroSAT prose† | FAttNet (Upgraded DeepLabv3+) | **87.26%** (GID Table 3) / **98.57%** (EuroSAT prose†) | **12.74%** (GID) / **1.43%** (EuroSAT†) `[Calc.]` | Not reported | Not reported | Not reported | Not reported |
| **Paper 8** (Jagannathan et al., 2025) | Katpadi S2 Seg (`256×256×3`, 2017–24) | IRUNet + TTA (`28.86 M`) | **98.21%** `[Rep., OA Seg.]` | **1.79%** `[Calc.]` | Not reported | **94.71%** `[Rep.]` | **89.19%** `[Rep.]` | **91.85%** `[Rep.]` |
| **Paper 9** (Acuña-Alonso et al., 2024) | EuroSAT RGB (68/17/15 split, `64×64×3`) | Custom 14-Layer Scratch CNN (`0.157 M`) | **88.00%** `[Rep.]` | **12.00%** `[Calc.]` | Not reported | Not reported | Not reported | Not reported |
| **Paper 10** (Voelsen et al., 2024) | Lower Saxony S2 SITS Seg | Swin Transformer + ST-TB | Not reported | Not reported | Not reported | Not reported | Not reported | **73%–79%** `[Rep.]` |
| **Proposed 1:** `Custom CNN` | EuroSAT | Lightweight Scratch CNN + BN/GAP | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** |
| **Proposed 2:** `ResNet50` | EuroSAT RGB (`70/15/15`, `N=4,050`) | ImageNet ResNet50 (`24.69 M`) | **98.30%** `[Meas.]` | **1.70%** `[Meas.]` | **4296.91 s** (`71.6 min`) `[Meas.]` | **98.31%** `[Meas.]` | **98.21%** `[Meas.]` | **98.25%** `[Meas.]` |
| **Proposed 3:** `ResNet50 + GCN` | EuroSAT RGB (`70/15/15`, `N=4,050`) | Pruned ResNet50 + GCN (`8.91 M`) | **98.40%** `[Meas.]` | **1.60%** `[Meas.]` | **7806.85 s** (`130.1 min`) `[Meas.]` | **98.37%** `[Meas.]` | **98.30%** `[Meas.]` | **98.33%** `[Meas.]` |
| **Proposed 4:** `ResNet50 + GAT` | EuroSAT RGB (`70/15/15`, `N=4,050`) | Pruned ResNet50 + GAT (`9.11 M`) | **98.32%** `[Meas.]` | **1.68%** `[Meas.]` | **7042.92 s** (`117.4 min`) `[Meas.]` | **98.28%** `[Meas.]` | **98.29%** `[Meas.]` | **98.28%** `[Meas.]` |
| **Proposed 5:** `ViT + GNN` | EuroSAT | Patch-Token ViT + GNN | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** | **Pending experiments** |

*\*Paper 5 accessible text reports class-specific Annual Crop metrics (`P=97.53%`, `R=99.26%`, `F1=98.26%`) rather than macro averages. †Paper 7 reports `98.57%` on EuroSAT in a single text sentence without any supporting EuroSAT table; formal Tables 2–3 report GID segmentation (`87.26%` OA, `77.03%` mIoU).*

### Table 4B: Additional Measured Workspace Baselines & Multispectral Extensions (`70/20/10` Split, `N = 2,700`, RTX 3050 6 GB)

| Workspace Model | Modality & Protocol | Test Accuracy | Error Rate | Training Time | Inference Latency (1×) | Precision / Recall / F1 | Params |
|---|---|---|---|---|---|---|---|
| `ViT-B/16` (`fine_tune`) `[Meas.]` | EuroSAT RGB (`70/20/10`, `seed=42`) | **98.59%** | **1.41%** | **8720.89 s** | `14.49 ms/img` | **98.61% / 98.52% / 98.56%** | `85.81 M` |
| `ConvNeXt-Tiny` (`fine_tune`) `[Meas.]` | EuroSAT RGB (`70/20/10`, `seed=42`) | **98.89%** | **1.11%** | **3496.41 s** | `4.12 ms/img` | **98.85% / 98.91% / 98.87%** | `27.83 M` |
| `DOFA-Base` (`fine_tune`) `[Meas.]` | EuroSAT All-13 (`70/20/10`, `seed=42`) | **98.85%** | **1.15%** | **13573.89 s** | `20.43 ms/img` | **98.85% / 98.77% / 98.81%** | `111.32 M` |
| `Swin-T` (`fine_tune`) `[Meas.]` | EuroSAT RGB (`70/20/10`, `seed=42`) | **98.37%** | **1.63%** | **5299.85 s** | `5.10 ms/img` | **98.33% / 98.33% / 98.32%** | `27.53 M` |
| `ConvNeXt-Tiny-ResGCN-MS13` `[Meas.]` | EuroSAT All-13 (`70/20/10`, 8× TTA) | **99.44%** | **0.56%** | **3258.03 s** | `3.53 ms/img` | `F1 reported in high_acc` | `28.60 M` |
| `Swin-Base-MS13` `[Meas.]` | EuroSAT All-13 (`70/20/10`, 8× TTA) | **99.48%** | **0.52%** | Measured in suite | `6.52 ms/img` | High-acc MS suite | ~87 M |

---

## 5. Fair Performance Comparison Audit & Standardized Protocol

Direct accuracy ranking across these 10 papers is scientifically invalid without controlling for nine confounding experimental factors:

1. **Classification vs. Semantic Segmentation:** Papers **1, 3, 4, 5, 6, 9** predict one class per `64 × 64` patch; Papers **2, 8, 10** (and Paper 7's tables) predict dense pixel masks with edge boundary errors and class imbalance, where mIoU (`70.33–88.96%`) is substantially harder to maximize than patch-level OA (`97.8–98.8%`).
2. **Dataset & Spatial Autocorrelation:** EuroSAT patches (`27,000` across Europe) are curatorial scene snapshots, whereas **Paper 2** (Lahore, `528` patches with `500 m` buffered radial holdouts), **Paper 8** (Katpadi, unaligned multi-year crops), and **Paper 10** (Lower Saxony SITS) reflect regional geographic generalization where spatial autocorrelation leakage must be explicitly blocked.
3. **RGB vs. 10/13-Band Sentinel-2 Multispectral Inputs:** **Papers 1, 3, 5** (and **Paper 2** Comb. 4–5) exploit Red-Edge (`B5–B7`), NIR (`B8/B8A`), and SWIR (`B11/B12`) channels. As Paper 2 proved quantitatively, adding all 10 bands + indices lifted U-Net++ Water IoU from `75.94%` to `88.93%` and Grassland IoU from `73.54%` to `78.88%`. Comparing RGB models (`88.00%`–`98.40%`) directly against 13-band models (`98.72%`–`98.82%`) confounds architectural gain with extra spectral physics.
4. **Train / Validation / Test Splits & Multi-Seed Variance:** Published splits vary widely: `70/15/15` over 5 seeds (Paper 1), `80/10/10` (Paper 5), `68/17/15` (Paper 9), `70/30` (Paper 7 prose), and `528`-patch radial holdout (Paper 2), while our own Task 1 (`70/15/15`, `N = 4,050`) differs from our Pilot (`70/20/10`, `N = 2,700`). A 0.2%–0.4% shift on `N = 2,700` corresponds to only `5–11` images.
5. **Input Resolution & Patch Scale:** `64 × 64` native (Papers 1, 9) vs. `224 × 224` upsampled pretrained inputs (Paper 3/6/local models) vs. `256 × 256` (Papers 2, 8) vs. `512 × 512` (Paper 7).
6. **Hardware Diversity:** NVIDIA Tesla P100 (Paper 2), GTX 1650 (Paper 7), RTX 3050 6 GB (local), and unreported GPUs (Papers 1, 3, 4, 5, 6, 8, 9, 10) render cross-paper wall-clock runtime comparisons invalid unless measured on the exact same GPU.
7. **Initialization & Fine-Tuning Strategy:** Training from scratch (Paper 9: `88.00%` RGB; Paper 1: `98.72%` MS-13) behaves oppositely to ImageNet transfer learning + fine-tuning (Paper 4: `+10–13%` over scratch; local `ViT-B/16` linear-probe `90.70%` vs. fine-tune `98.59%`).
8. **Test-Time Augmentation (TTA):** Paper 8's jump from `94.90%` (`IRUNet`) to `98.21%` (`IRUNet + TTA`) proves TTA alone can add **+3.31 percentage points**, invalidating non-TTA vs. TTA model rankings.
9. **Inconsistent Metric Definitions:** Paper 5 reports per-class Annual Crop P/R/F1 in accessible snippets rather than macro averages; Paper 10 reports multi-temporal Mean F1; Papers 2 & 8 report IoU/DSC alongside OA.

### Recommended Unified Fair Comparison Protocol
To fairly evaluate `Custom CNN`, `ResNet50`, `ResNet50 + GCN`, `ResNet50 + GAT`, and `ViT + GNN`, enforce a **controlled two-track benchmark**:
- **Dataset & Split:** Identical stratified `70% train / 15% val / 15% test` (`18,900 / 4,050 / 4,050`) across **3–5 fixed seeds** (`42, 123, 456`) with paired McNemar tests on identical test indices.
- **Controlled Spectral Tracks:** Track A (**RGB 3-band**, `224 × 224` bilinear/bicubic upsampling with ImageNet normalization) vs. Track B (**Multispectral 13-band**, per-band dataset standardization).
- **Standardized Training & Reporting:** Same AdamW + cosine schedule, unified augmentation policy, single-pass inference (`1×`, without TTA) as primary metric (TTA reported only in a separate ablation column), on identical hardware (`RTX 3050 6 GB`), logging Accuracy, Macro P/R/F1, Kappa, Parameters, FLOPs, Epoch Convergence Time, Total Wall-Clock Time, and Batch-1 Inference Latency (`ms/img`).

---

## 6. Accuracy, Error-Rate, Training-Time, and P/R/F1 Analysis

All four comparison charts below plot **strictly verified values only**, excluding papers where a metric is `Not reported` and excluding `Pending experiments` models.

1. **Test / Overall Accuracy Chart:** [test_accuracy_comparison.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_new10/test_accuracy_comparison.png)
2. **Error Rate Chart ($100 - \text{Accuracy}$):** [error_rate_comparison.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_new10/error_rate_comparison.png)
3. **Training Time Chart:** [training_time_comparison.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_new10/training_time_comparison.png)
4. **Precision, Recall & F1-Score Chart:** [prf1_comparison.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_new10/prf1_comparison.png)

### Analytical Findings Across the Charts

1. **Which architecture achieves the highest accuracy?**  
   Among the 10 published papers, **Paper 3** (`Dual-stream MobileNetV2 + spectral CNN + physics-informed attention`, Kibria et al., 2026) achieved the highest verified accuracy at **98.82% ± 0.08%** on EuroSAT multispectral, narrowly edging out **Paper 5** (`WRN-DSPViT + SE`, **98.80%**) and **Paper 1** (`MS-AttNet`, **98.72% ± 0.21%**). Among our core RGB experiments, `ResNet50 + GCN` (**98.40%**, `70/15/15`) and `ViT-B/16` (**98.59%**, `70/20/10`) lead our core baselines, while our follow-up 13-band models reached **99.44%** (`ConvNeXt-Tiny-ResGCN-MS13`) and **99.48%** (`Swin-Base-MS13`).

2. **Which architecture has the lowest error rate?**  
   **Paper 3** has the lowest published error rate at **1.18%** `[Calculated]` (followed closely by **Paper 5** at **1.20%** and **Paper 1** at **1.28%**). Conversely, the highest error rates appear in **Paper 7 (GID semantic segmentation)** (**12.74%**) and **Paper 9** (4-layer scratch RGB CNN, **12.00%**). Locally on `70/15/15` RGB, `ResNet50 + GCN` achieved the lowest error (**1.60%**, `65/4050` errors vs. `69/4050` for `ResNet50`).

3. **Which architecture trains fastest?**  
   Across the **10 published papers, 0 of 10 reported total wall-clock training time**, making cross-paper training speed comparison impossible without replication. Within **Paper 2** (`Tesla P100`, Table 5), `DeepLabV3+` and `SegFormer` ran fastest per epoch (**~16.0 s/epoch**), followed by `U-Net` (**~17.0 s/epoch**), `U-Net++` (**~21.0 s/epoch**), and `CNN-BiLSTM` (**~22.0 s/epoch**). Within our uniform `RTX 3050 6 GB` benchmark on EuroSAT, **`ResNet50`** (`4296.9 s` / `71.6 min`) trained **1.64× faster** than `ResNet50 + GAT` (`7042.9 s`) and **1.82× faster** than `ResNet50 + GCN` (`7806.8 s`), while `ViT-B/16` (`8720.9 s`) was slowest among core runs.

4. **Which model provides the best balance between accuracy and computational cost?**  
   - **Published Multispectral Champion:** **Paper 1 (`MS-AttNet`)** delivers **98.72%** EuroSAT accuracy (macro F1 **98.68%**) with just **1.32M parameters** (vs. `3.26M` in Paper 5 and `3.86M` in Paper 3), while **Paper 3** reaches the highest scalar accuracy (**98.82%**) with `3.86M` parameters.  
   - **Published Segmentation Champion:** **Paper 2 (`U-Net++`)** achieves top mIoU (**85.19%**, OA **94.28%**) with the smallest parameter footprint (**8.94M**) in its five-model comparison, dramatically outperforming the 8.8× larger `CNN-BiLSTM` (`78.81M`, `73.75%` mIoU).  
   - **Local Parameter-vs-Runtime Trade-off:** `ResNet50 + GCN` cuts parameters by **63.9%** (`8.91M` vs. `24.69M` for `ResNet50`) while improving accuracy (`98.40%` vs. `98.30%`), though unoptimized graph construction increased training and single-image inference latency (`13.63 ms/img` vs. `9.15 ms/img`).

5. **Does higher accuracy always come with higher computational cost?**  
   **No.** Three empirical counterexamples appear directly in this literature and workspace:  
   - **Paper 1 (`MS-AttNet`):** `1.32M` params → **98.72%** vs. ResNet-50 `23.56M` params → **97.90%**.  
   - **Paper 2 (`U-Net++` vs. `CNN-BiLSTM` & `SegFormer`):** `8.94M` params → **94.28%** OA vs. `78.81M` (`89.08%`) and `60.49M` (`87.25%`).  
   - **Paper 8 (`IRUNet + TTA`) vs. `Paper 1`/`Paper 3`:** `28.86M` params achieved lower segmentation accuracy (`98.21%`) and lower F1 (`91.85%`), though on a much harder pixel-wise mapping task. Conversely, among heavy pretrained RGB baselines, **13-band domain-aligned inductive bias yields far larger accuracy-per-FLOP gains than simply scaling model parameters**.

---

## 7. Research Gap Identification

Based on a direct audit of all 10 papers, seven concrete gaps emerge:

1. **Limitations of Existing CNN Architectures:**  
   Small scratch CNNs (Paper 9: **88.00%**) underfit complex land-cover boundaries, while deeper local CNNs (Paper 4 `MobileNetV3`/`ResNet34`, Paper 8 `IRUNet`) process patches strictly over fixed rectangular receptive fields, struggling when classes share local color/texture (e.g., `AnnualCrop` vs. `PermanentCrop`, `Highway` vs. `River`, low-density `Residential` vs. `HerbaceousVegetation` in Paper 9).
2. **Limitations of ResNet-Based Approaches:**  
   Standard `ResNet-50` (Paper 6; local baseline `24.69M` params) compresses the final `7 × 7` spatial grid using Global Average Pooling, discarding pairwise structural layout between sub-regions. Moreover, Paper 6 applies ResNet-50 solely as a black-box classifier inspected post-hoc with Grad-CAM/LIME rather than enforcing structural relational inductive bias inside the network.
3. **Limitations of Vision Transformers:**  
   Pure Transformers struggle under moderate sample sizes without strong spatial priors (**Paper 2**: `SegFormer` lagged `U-Net++` by **14.86 mIoU points**, `70.33%` vs. `85.19%`, and **ImageNet pretraining hurt SegFormer** on multispectral input) or require high parameter budgets (**Local `ViT-B/16`**: `85.81M` params, `8720.9 s` training) and multi-temporal complexity (**Paper 10**: `Swin + ST-TB`, `73%–79%` F1). Hybrid CNN+ViT designs like Paper 5 (`WRN-DSPViT`, `3.26M`, `98.80%`) address this via SE-CNN stems, yet still lack explicit graph message passing.
4. **Limitations of RGB-Only Satellite Imagery:**  
   RGB-only pipelines (Paper 9, Paper 6, and our baseline RGB runs) omit Sentinel-2's **Red-Edge (B5–B7), NIR (B8/B8A), and SWIR (B11–B12)** channels, which encode chlorophyll vigor, canopy moisture, and soil/built-up mineralogy. Paper 2 proved SWIR alone lifted Water IoU by `+12.15` points and Red-Edge lifted Grassland IoU (`73.54% → 78.88%`), while Papers 1, 3, and 5 all exceed `98.7%` by leveraging 13-band inputs.
5. **Whether Spatial Relationships Between Image Patches Are Explicitly Modelled:**  
   None of the 10 selected papers construct explicit region-adjacency or feature-similarity graphs over intra-image sub-regions or patch nodes: **Papers 1, 3, 4, 5, 6, 9** use convolutional pooling, channel attention, or token self-attention; **Papers 2, 7, 8, 10** use skip connections, BiLSTMs, ASPP, or shifted-window self-attention.
6. **GNN (GCN / GAT) Usage in Broader EuroSAT/Sentinel-2 LULC Literature (Literature Integrity Check):**  
   Graph Neural Networks are **not completely unexplored** in LULC remote sensing—Paper 8 itself cites prior GNN time-series ensembling on Sentinel-2 (ref. to GNN-based spatial-temporal modeling), and broader RS literature includes GraphSAGE/GCN/Hypergraph CNNs (`HGCNN`) for scene graphs, superpixel graphs, and hyperspectral spatial-spectral graphs. However, **systematic, controlled comparisons of `CNN` vs. `CNN+GCN` vs. `CNN+GAT` (and `ViT+GNN`) on identical EuroSAT splits with full compute/latency/error-pair auditing remain sparse**, especially paired with both RGB and 13-band ablations.
7. **Opportunities for Hybrid CNN-GNN Architectures:**  
   Pairing a compact CNN stem (such as pruned ResNet50 `8.91M` or `ConvNeXt-Tiny` / `MobileNetV3`) with residual GNN message passing enables explicit structural modeling across image sub-regions without quadratic ViT memory overhead—provided graph construction overhead is kept lightweight so latency does not negate parameter savings.

---

## 8. Expected Research Contribution

We evaluate the research potential of:

> **A Spatial Relationship-Aware Hybrid ResNet50-GNN Framework for Land Use and Land Cover Classification Using Satellite Imagery**

Rather than assuming accuracy gains a priori, we formulate four **testable scientific hypotheses**—and report what our already-completed RGB (`70/15/15`, `N = 4,050`) runs reveal:

- **Hypothesis 1 (GCN Structural Smoothing):** *Replacing Global Average Pooling in `ResNet50` with a spatial `7 × 7` GCN head (`ResNet50 + GCN`) improves spatial feature consistency.*  
  *Preliminary Local Evidence:* **Partially supported in RGB**—`ResNet50 + GCN` reached **98.40%** (`65/4050` errors, Macro F1 **98.33%**) vs. `ResNet50` **98.30%** (`69/4050` errors, Macro F1 **98.25%**) while using **63.9% fewer parameters** (`8.91M` vs. `24.69M`), at the cost of higher training time (`7806.8 s` vs. `4296.9 s`) and inference latency (`13.63` vs. `9.15 ms/img`).
- **Hypothesis 2 (GAT Selective Neighbor Weighting):** *Attention-weighted aggregation (`ResNet50 + GAT`) outperforms uniform GCN normalization by suppressing irrelevant background patch edges.*  
  *Preliminary Local Evidence:* **Mixed / nuanced**—`ResNet50 + GAT` achieved **98.32%** (`68/4050` errors, `9.11M` params, `16.87 ms/img`), slightly lower than `ResNet50 + GCN` (`98.40%`), suggesting multi-head attention on small `7 × 7` grids requires stronger regularization or spectral richness to beat simpler GCN smoothing.
- **Hypothesis 3 (Confusing Class Pair Disambiguation):** *Graph message passing reduces errors between visually similar classes.*  
  *Preliminary Local Evidence:* **Confirmed selectively, not uniformly**—on `AnnualCrop vs. PermanentCrop`, total errors dropped from **19** (`ResNet50`) to **13** (`ResNet50 + GCN`, `-31.6%`) and **16** (`ResNet50 + GAT`); `PermanentCrop vs. Pasture` dropped to **0** errors for `ResNet50` and `ResNet50 + GAT` (vs. `2` for `GCN`). However, `Highway vs. River` errors slightly increased (`5` baseline vs. `7` GCN / `6` GAT), showing that spatial graphs help broad texture mosaics (`Crop`/`Pasture`) more than thin linear corridors (`Highway`/`River`) in `64 × 64` RGB patches.
- **Hypothesis 4 (ViT + GNN & Multispectral Extension):** *Extending GNN heads to patch-token Transformers (`ViT + GNN`, pending) and 13-band Sentinel-2 inputs narrows the remaining 1.6% error gap.*  
  *Status:* `ViT + GNN` remains **Pending experiments**; follow-up 13-band residual GNN results (`ConvNeXt-Tiny-ResGCN-MS13`: **99.44%** with 8× TTA on `70/20/10`) support pursuing 13-band residual GNN fusion in a fair `70/15/15` multi-seed protocol.

---

## 9. Final Research Recommendations

1. **Five Most Relevant Papers to Cite as Primary References:**
   - **Paper 1 (Serek et al., 2026)** — *Sci. J. Astana IT Univ.* (`10.37943/dujj6958`): Exact stratified `70/15/15`, 5-seed EuroSAT MS benchmark (`98.72%`, `1.32M` params) + SHAP/Grad-CAM validation.
   - **Paper 3 (Kibria et al., 2026)** — *RSASE*, **Q1** (`10.1016/j.rsase.2026.102082`): Highest verified EuroSAT accuracy (**98.82%**) via dual-stream RGB+MS and physics-informed band attention.
   - **Paper 5 (Hussain et al., 2025)** — *Big Earth Data*, **Q2** (`10.1080/20964471.2025.2587987`): Compact CNN-ViT hybrid benchmark (`WRN-DSPViT+SE`, **98.80%**, `3.26M` params).
   - **Paper 2 (Younas et al., 2026)** — *Geomatics*, **Q2** (`10.3390/geomatics6050111`): Gold-standard experimental protocol for spectral band ablation (SWIR/Red-Edge IoU impact) and spatial autocorrelation holdouts.
   - **Paper 6 (Karunasri et al., 2025)** — *IEEE Access*, **Q1** (`10.1109/ACCESS.2025.3612014`): Establishes ResNet-50 Grad-CAM/LIME interpretability gaps on EuroSAT that justify spatial-relational architectures.
2. **Strongest Base Paper for Your Research:**  
   **Paper 1 (`Serek et al., 2026`)** for **experimental protocol alignment** (same `70/15/15` 5-seed split and EuroSAT 13-band discipline), paired with **Paper 3 (`Kibria et al., 2026`)** as the **Q1 state-of-the-art dual-stream baseline** to benchmark against.
3. **Best Baseline Architecture:**  
   `ResNet50` (for direct architectural comparison with Paper 6 and our GNN heads), complemented by a compact pretrained backbone (`ConvNeXt-Tiny` or `MobileNetV3` as in Paper 4) so efficiency comparisons against `1.3M–3.9M` SOTA models remain competitive.
4. **Best GNN Architecture to Implement First:**  
   **GCN first, followed by GAT**—our controlled `70/15/15` results already show `GCN` (`98.40%`, `8.91M`, `13.63 ms/img`) outperformed `GAT` (`98.32%`, `9.11M`, `16.87 ms/img`) in accuracy, F1, parameter count, and inference latency on `7 × 7` ResNet50 grids. Next, incorporate **residual skip connections (`ResGCN`)** and **13-band fusion**.
5. **Recommended Experiments & Ablation Studies:**
   - Run `Custom CNN` and `ViT + GNN` under the exact `70/15/15` (`N = 4,050`, 5 seeds) split.
   - Graph topology ablation: `4-neighbor` vs. `8-neighbor` vs. **feature-$k$-NN** vs. hybrid spatial+feature adjacency.
   - Spectral ablation (following Paper 2): `RGB (3)` vs. `RGB+NIR (4)` vs. `RGB+RE+SWIR` vs. `All-13 bands`.
   - Readout & residual ablation: `GAP` vs. `GCN` vs. `ResGCN` vs. `GAT`, quantifying exact confusion-pair shifts (`AnnualCrop/PermanentCrop`, `Highway/River`) and paired McNemar $p$-values.
   - XAI comparison: Grad-CAM + GNN edge/node attention maps vs. Paper 6's plain ResNet-50 Grad-CAM/LIME.
6. **Realistic Evaluation Methodology:**  
   Report 5-seed mean ± SD for Overall Accuracy, Error Rate, Macro Precision, Macro Recall, Macro F1, Kappa, Trainable Params, FLOPs, Total Training Time, Batch-1 Inference Latency (`ms/img`), and strict `1×` (no-TTA) vs. `TTA` metrics on a single GPU.
7. **Potential Novelty & Publication Contribution:**  
   A Q1/Q2-publishable contribution lies not in claiming GNNs are untested in remote sensing, but in delivering the **first multi-seed, compute-and-latency-audited ablation connecting CNN/ViT patch-node graphs (`GCN` vs. `GAT` vs. `ResGCN`), RGB vs. 13-band spectral physics, and XAI edge-attention attribution** under unified EuroSAT and geographic generalization tests.
8. **Proposed Research Title:**  
   *"Spatial Relationship-Aware Hybrid CNN–GNN Architectures for Multispectral Land Use and Land Cover Classification: Accuracy, Efficiency, and Confusion-Pair Analysis on EuroSAT and Sentinel-2"*

---

## 10. Sources, Verification & Reliability Audit

| Paper | DOI | Verification Source Accessed | Verified Journal Quartile (SCImago SJR) | Audit / Reliability Notes |
|---|---|---|---|---|
| **Paper 1** | [`10.37943/dujj6958`](https://doi.org/10.37943/dujj6958) | OpenAlex metadata + indexed article/ResearchGate/DSML summaries (journal OA PDF timed out) | **Not SJR-ranked** (DOAJ/Crossref) | `98.72 ± 0.21%`, F1 `0.9868`, `1.32M` params, `70/15/15` ×5 seeds verified; GPU hardware & scalar training time NR |
| **Paper 2** | [`10.3390/geomatics6050111`](https://doi.org/10.3390/geomatics6050111) | **Full 33-page OA PDF** downloaded & audited (Tables 1–5, Algorithm 1, Sec. 2.7, 4.6) | **Q2** (*Geomatics*, MDPI) | Regional Sentinel-2 segmentation (Lahore), **not EuroSAT**; all metrics & Tesla P100 per-epoch times directly verified |
| **Paper 3** | [`10.1016/j.rsase.2026.102082`](https://doi.org/10.1016/j.rsase.2026.102082) | OpenAlex metadata + Elsevier/ResearchGate abstract excerpts (full text paywalled) | **Q1** (*RSASE*, Elsevier) | `98.82 ± 0.08%`, `3.86M` params, `64.97 ± 0.23 ms` verified; splits, training epochs, P/R/F1 NR |
| **Paper 4** | [`10.1007/s10661-026-15391-1`](https://doi.org/10.1007/s10661-026-15391-1) | **NCBI PubMed (`PMID 42068382`) XML** + Springer/ResearchGate excerpts | **Q2** (*Environ. Monit. Assess.*) | `97.83%` (`MobileNetV3`), `18.3 ms` verified; splits, params, macro P/R/F1 NR |
| **Paper 5** | [`10.1080/20964471.2025.2587987`](https://doi.org/10.1080/20964471.2025.2587987) | OpenAlex metadata + Taylor & Francis / ResearchGate indexed excerpts (HTTP 403 on full PDF) | **Q2** (*Big Earth Data*, T&F) | `98.80%`, `3.26M` params, `80/10/10` split, Adam `lr=0.001`, 30 epochs, batch `32` verified; macro P/R/F1 NR |
| **Paper 6** | [`10.1109/access.2025.3612014`](https://doi.org/10.1109/access.2025.3612014) | OpenAlex metadata + IEEE Access / SRU / ResearchGate summaries | **Q1** (*IEEE Access*) | Focuses on Grad-CAM/LIME explanation evaluation (Tables 1–3); test accuracy & P/R/F1 NR in public records |
| **Paper 7** | [`10.1371/journal.pone.0309997`](https://doi.org/10.1371/journal.pone.0309997) | **Full PLOS ONE XML + 15-page PDF (`PMC11793730`)** downloaded & audited (Tables 1–3, Sec. 4.1–5) | **Q1** (SCImago SJR; ~Q2 WoS JCR) | **Discrepancy audited:** Formal Tables 1–3 report GID segmentation (`87.26%` OA, `77.03%` mIoU); EuroSAT (`98.57%`) appears only in 1 sentence of Sec. 4.1 (`TensorFlow 2.5` vs `PyTorch` mismatch) |
| **Paper 8** | [`10.1038/s41598-025-12512-7`](https://doi.org/10.1038/s41598-025-12512-7) | **Full PMC XML (`PMC12334696`)** downloaded & audited (Tables 1–3, Methods, Limitations) | **Q1** (*Scientific Reports*, Nature) | Regional Katpadi S2 segmentation (**not EuroSAT**); `98.21%` OA, `P=94.71%`, `R=89.19%`, `F1=91.85%`, `28.86M` params verified |
| **Paper 9** | [`10.1016/j.mex.2024.102719`](https://doi.org/10.1016/j.mex.2024.102719) | **Full PMC XML (`PMC11041907`)** downloaded & audited (Tables 1–2, Figs. 2–9) | **Q2 (2024) / Q1 (2025)** (*MethodsX*) | `91%` train, `88%` EuroSAT test acc, `157,018` `[Calc.]` params, `68/17/15` split, 50 epochs verified; P/R/F1 & hardware NR |
| **Paper 10** | [`10.1007/s41064-024-00299-7`](https://doi.org/10.1007/s41064-024-00299-7) | OpenAlex metadata + Leibniz Univ. Hannover (`uni-hannover.de`) & ResearchGate summaries | **Q1** (*PFG*, Springer) | Lower Saxony S2 SITS segmentation (**not EuroSAT**); `73%–79%` Mean F1 verified; scalar OA & hardware NR |
| **Local Workspace** | Local experiments | [final_comparison_table.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/outputs/results/final_comparison_table.csv), [resnet50_baseline_metrics.json](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/outputs/results/resnet50_baseline_metrics.json), [resnet50_gcn_metrics.json](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/outputs/results/resnet50_gcn_metrics.json), [resnet50_gat_metrics.json](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/outputs/results/resnet50_gat_metrics.json), [all_seed_runs.csv](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/all_seed_runs.csv) | Workspace experimental logs | Directly measured on NVIDIA RTX 3050 6 GB (`70/15/15` core suite + `70/20/10` pilot/MS-13 extensions) |
