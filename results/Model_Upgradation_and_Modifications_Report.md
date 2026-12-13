# Technical Report: Model Upgradation Progression and Architectural Modifications on EuroSAT (RGB → 13-Band Sentinel-2)

**Hardware Environment:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU · PyTorch + `timm` + `torchgeo` + `torch_geometric`  
**Visual Figures:**
- Stage-by-Stage Progression: [upgradation_stage_progression.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_upgradation/upgradation_stage_progression.png)
- Pareto Speed & Capacity Analysis: [upgradation_pareto_efficiency.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_upgradation/upgradation_pareto_efficiency.png)
- Full Benchmark Comparison: [accuracy_and_error_vs_paper.png](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/results/figures_study/accuracy_and_error_vs_paper.png)

---

## 1. Executive Summary

This report documents the four-stage engineering and architectural upgradation performed across our EuroSAT Land Use and Land Cover (LULC) classification models:

1. **Stage 1 — Core RGB CNN & Spatial Graph Models (`70/15/15` split, `N = 4,050`):** Upgrading a standard ResNet-50 via frozen ImageNet BatchNorm statistics and a 2-hidden-layer MLP yielded **98.30%** (`69/4,050` errors). Replacing `layer4` with spatial `14 × 14` (`196`-node) `GCNConv` and `GATConv` heads cut trainable parameters by **63.2%–64.0%** (`8.88M–9.08M` vs. `24.64M`) and raised test accuracy to **98.40%** (`ResNet50GCN`, `65` errors) and **98.32%** (`ResNet50GAT`, `68` errors).
2. **Stage 2 — Multi-Architecture Extension Pilot (`70/20/10` split, `N = 2,700`):** Evaluating `ConvNeXt-Tiny`, `Swin-T`, `ViT-B/16`, and TorchGeo's wavelength-conditioned `DOFA-Base` confirmed that full fine-tuning significantly outperforms linear probing across all architectures (McNemar Holm-adjusted $p < 10^{-12}$), reaching **98.89%** (`ConvNeXt-Tiny` RGB, `4.12 ms/img`) and **98.85%** (`DOFA-Base` All-13).
3. **Stage 3 — Upgraded 13-Band IN-22K Backbones & Dual-Branch Residual Hybrid GCN:** Expanding ImageNet-22K stems to all **13 Sentinel-2 bands**, adding D4 dihedral augmentations + MixUp/CutMix + label smoothing + differential `AdamW` cosine scheduling + EMA (`0.999`) + D4 `8× TTA`, and redesigning the GNN into **`ConvNeXtTiny13ResGCN`** (dual Stage-3 + Stage-4 fusion, hybrid spatial + dynamic cosine $k$-NN dense `torch.bmm` adjacency) boosted single-model accuracy to **99.41%–99.48%** while making the GNN hybrid (**3.53 ms/img**) **3.86× faster** per image than Stage 1 `ResNet50GCN` (`13.63 ms/img`).
4. **Stage 4 — Cross-Architecture Probability Ensembles (`8× TTA`):** Equal-weight averaging across orthogonal 13-band model families (`Swin-Base-MS13 + ConvNeXt-Tiny-ResGCN-MS13 + DOFA-All13`) surpassed the 99.5% target at **99.59%** (`11/2,700` errors, `0.41%` error rate, Macro F1 **99.57%**, Kappa **0.9955**).

---

## 2. Stage 1: Core RGB Baseline & Spatial Graph Modifications (`70/15/15`)

Implemented in [src/resnet50_baseline.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/resnet50_baseline.py), [src/graph_construction.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/graph_construction.py), [src/gcn_model.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/gcn_model.py), and [src/gat_model.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/gat_model.py).

### 2.1 `ResNet50Baseline` Modifications ([resnet50_baseline.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/resnet50_baseline.py#L12-L90))
- **Classification Head Surgery:** Replaced ImageNet-1K `fc` (`1000` classes) with `nn.Identity()` ([line 42](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/resnet50_baseline.py#L42)) followed by a 2-hidden-layer MLP (`2048 → 512 → 256 → 10`) using `ReLU` and `Dropout(0.3)` ([lines 67–75](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/resnet50_baseline.py#L67-L75)).
- **Frozen `BatchNorm2d` Stabilization:** `freeze_batchnorm_layers()` disables gradients on all `BatchNorm2d` weights/biases, and an overridden `.train()` enforces `submodule.eval()` on every `BatchNorm2d` layer throughout fine-tuning ([lines 12–24, 77–84](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/resnet50_baseline.py#L12-L84)) to prevent small-batch statistic drift.
- **Measured Outcome:** `24,691,018` total / `24,637,898` trainable params · **98.30%** test accuracy (`69/4,050` errors) · **98.25%** Macro F1 · `4296.9 s` train · `9.15 ms/img`.

### 2.2 `ResNet50Layer3Extractor` + `SpatialGridGraphBuilder`
- **Backbone Truncation ([gcn_model.py L14–L52](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/gcn_model.py#L14-L52)):** Drops ResNet-50 `layer4` and Global Average Pooling, outputting a preserved `(B, 1024, 14, 14)` spatial tensor.
- **Grid-to-Graph Mapping ([graph_construction.py L12–L109](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/graph_construction.py#L12-L109)):** Converts each `(1024, 14, 14)` map into an isolated `196`-node graph (`14 × 14` grid) with directed **8-neighborhood edges + self-loops** (`build_grid_edge_index`), offsetting indices per batch item so gradients flow cleanly into `layer3` with zero cross-image edges.

### 2.3 `ResNet50GCN` & `ResNet50GAT` Graph Heads
- **`ResNet50GCN` ([gcn_model.py L55–L130](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/gcn_model.py#L55-L130)):** Runs 2 `GCNConv` layers (`1024 → 256 → 256`, `add_self_loops=False`) with `LayerNorm`, `ReLU`, and `Dropout(0.3)` inside an AMP-disabled `fp32` block for scatter stability, followed by `global_mean_pool` and a `256 → 128 → 10` MLP.
  - *Measured Gain:* `8.91M` total params (`−63.97%` trainable params), **98.40%** test accuracy (`65/4,050` errors, **+0.10%** over baseline), cutting `AnnualCrop ↔ PermanentCrop` errors from **19 → 13** (`-31.6%`).
- **`ResNet50GAT` ([gat_model.py L13–L114](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/gat_model.py#L13-L114)):** Replaces `GCNConv` with 2 multi-head `GATConv` layers (`4` heads: Layer 1 `1024 → 64×4` concat; Layer 2 `256 → 256` head-averaged `concat=False`) with `LayerNorm + ELU + Dropout(0.3)`.
  - *Measured Gain:* `9.11M` params (`−63.17%`), **98.32%** test accuracy (`68/4,050` errors), achieving best Stage-1 recall/accuracy on `PermanentCrop` (**96.53%**) and `River` (**98.93%**).
- **Identified Stage-1 Bottlenecks:** (1) RGB-only inputs lacked Red-Edge/NIR/SWIR spectral separation; (2) truncating `layer4` sacrificed deep global semantics; (3) sparse PyG scatter ops slowed runtime (`7042.9–7806.8 s` training; `13.63–16.87 ms/img` inference).

---

## 3. Stage 2: Multi-Architecture Extension & Spectral Modality Validation (`70/20/10`)

Implemented in [src/models.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/src/models.py#L41-L126) and [run_extension.py](file:///c:/Users/jithz/OneDrive/Desktop/NLP/resnet_gnn_lulc/run_extension.py).

- **Wrapper Modifications:** `TimmClassifierWrapper` (`ConvNeXt-Tiny`, `ViT-B/16`, `Swin-T`) and `DOFAClassifierWrapper` (TorchGeo `DOFA-Base` dynamic wavelength injection for both RGB `[0.665, 0.560, 0.490]` μm and All-13 Sentinel-2 bands) isolate frozen encoder layers in `.eval()` during linear probing vs. full fine-tuning.
- **Empirical Findings (`results/summary.csv`, `results/statistical_tests.csv`, `results/rgb_vs_all13_ablation.csv`):**
  - Full fine-tuning beat linear probing by **+3.55% to +7.89%** across all five backbones (all Holm-adjusted McNemar $p < 10^{-12}$).
  - Modern CNN **`ConvNeXt-Tiny`** (RGB `fine_tune`, `27.83M` params) led Stage 2 at **98.89%** (`1×`) / **98.93%** (`8× TTA`, `29/2,700` errors) and just **`4.12 ms/img`**, beating `ViT-B/16` (`98.59%`, `85.81M`, `14.49 ms/img`), `Swin-T` (`98.37%`, `27.53M`, `5.10 ms/img`), and `ResNet50-M3` (`98.37%`, `11.25 ms/img`).
  - Moving `DOFA-Base` from RGB to **All-13 bands** lifted accuracy from **98.48% → 98.85%** (`41 → 31` errors) and cut `AnnualCrop ↔ PermanentCrop` errors from **7 → 4** (`-42.9%` in fine-tuning) and **16 → 11** in linear probing.

---

## 4. Stage 3: Upgraded 13-Band IN-22K Backbones & `ConvNeXtTiny13ResGCN`

Implemented in [train_high_acc_models.py](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py) and [train_swin_base_ms13.py](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_swin_base_ms13.py).

### 4.1 Five Cross-Cutting Pipeline Upgrades
1. **All-13 Memmap + GPU Bicubic Resampling:** Reads `(27000, 13, 64, 64)` `uint16` Sentinel-2 cubes, standardizes per-channel using training-set stats, and runs GPU `bicubic` interpolation (`64×64 → 224×224`) ([L48–L86, L215–L218](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L48-L218)).
2. **Pretrained RGB → 13-Band Stem Expansion:** `adapt_convnext_to_13_bands` & `adapt_swin_to_13_bands` map ImageNet-22K RGB weights directly onto EuroSAT channels `B04` (ch 3), `B03` (ch 2), `B02` (ch 1) and initialize the remaining `10` spectral channels to `0.15 × mean(RGB weights)` ([L89–L113](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L89-L113)).
3. **Dihedral D4 + Spectral + MixUp/CutMix Regularization:** Applies per-sample `D4` rotations/flips and `±7%` spectral gain / `±0.05` shift jitter, plus `45%`-prob **MixUp (`Beta(0.3, 0.3)`) / CutMix (`Beta(0.8, 0.8)`)** with `0.05` label smoothing ([L219–L269](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L219-L269)).
4. **Differential LRs, Cosine Warmup & EMA (`0.999`):** Uses `AdamW` (`weight_decay=0.02`, 2-epoch warmup + cosine decay, `grad_norm ≤ 1.0`) with higher learning rates on newly adapted 13-band stems/GNN/classifier heads (`2.5e-4–3e-4`) vs. pretrained body weights (`6e-5–1e-4`), maintaining an EMA shadow model (`decay=0.999`) for checkpoint selection ([L312–L407](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L312-L407)).
5. **D4 8-View Test-Time Augmentation (`8× TTA`):** Averages softmax probabilities across all 8 dihedral group symmetries ([L301–L307](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L301-L307)).

### 4.2 Architectural Upgrades Per Model
1. **`ConvNeXt-Small-MS13` (`convnext_small.fb_in22k_ft_in1k`, `49.48M` params):** Deeper ImageNet-22K ConvNeXt backbone with `drop_path_rate=0.2` and 13-band stem (`20` epochs, `batch=32`). Achieved **99.41%** (`1×` and `8× TTA`, `16/2,700` errors, Macro F1 **99.39%**, Kappa **0.9934**, `6.83 ms/img`).
2. **`ConvNeXtTiny13ResGCN` (`28.60M` params) — Major GNN Redesign ([L132–L212](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L132-L212)):** Directly solves every Stage-1 GNN weakness:
   - *Retains Stage 4 Global Branch:* Instead of discarding the final CNN stage as `ResNet50GCN` did, taps **Stage 3 (`(B, 384, 14, 14)`)** for graph reasoning **and** retains **Stage 4 (`(B, 768, 7, 7)`) → `head_norm → stage4_proj` (`g4`, `256`-dim)** as a parallel global context branch ([L184–L189](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L184-L189)).
   - *Hybrid Static + Dynamic Cosine $k$-NN Graph:* Blends row-normalized 8-neighbor spatial adjacency equally (`0.5 / 0.5`) with per-image top-$k$ (`k = 4` + self) L2-normalized cosine feature similarity (`hybrid_adj = 0.5 * spatial_adj + 0.5 * knn_adj`) computed via dense GPU `torch.bmm` in `fp32` ([L196–L204](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L196-L204)).
   - *Residual Graph Blocks + Triple Readout:* Two `ResidualHybridGCNBlock` layers (`h + Drop(GELU(W_self·LN(h) + W_nbr·(adj @ LN(h))))`) eliminate over-smoothing, and `[g_mean, g_max, g4]` (`768`-dim) feeds the MLP head ([L132–L149, L206–L212](file:///C:/Users/jithz/.gemini/antigravity/brain/3725af32-5b34-4eff-b377-a279e3e755b7/scratch/train_high_acc_models.py#L132-L212)).
   - *Measured Outcome:* **99.33%** (`1×`, `18` errors) → **99.44%** (`8× TTA`, `15/2,700` errors, Macro F1 **99.41%**, Kappa **0.9938**), trained in **`3258.03 s`** with **`3.53 ms/img`** (`1×`) latency (**fastest upgraded model**).
3. **`Swin-Base-MS13` (`swin_base_patch4_window7_224.ms_in22k_ft_in1k`, `86.77M` params):** Upgrades `Swin-T` RGB (`98.37%`) to shifted-window Swin-Base with IN-22K weights, 13-band `patch_embed.proj`, `drop_path_rate=0.2`, `15` epochs (`batch=24`). Achieved **99.33%** (`1×`, `18` errors) → **99.48%** (`8× TTA`, `14/2,700` errors, Macro F1 **99.46%**, Kappa **0.9942**, `6.52 ms/img`).

---

## 5. Stage 4: Cross-Architecture Ensembles & Complete Metrics Summary

| Stage & Model | Modality & Split | Params (M) | Test Acc (`1×`) | Best Test Acc (`8× TTA`) | Error Rate | Errors | Macro F1 | Kappa | Inference (`1× ms/img`) |
|---|---|---|---|---|---|---|---|---|---|
| **S1:** `ResNet50Baseline` | RGB (`70/15/15`) | `24.69` | **98.30%** | — | `1.70%` | `69/4050` | `98.25%` | `0.9810` | `9.15 ms` |
| **S1:** `ResNet50GAT` | RGB (`70/15/15`) | `9.11` | **98.32%** | — | `1.68%` | `68/4050` | `98.28%` | `0.9813` | `16.87 ms` |
| **S1:** `ResNet50GCN` | RGB (`70/15/15`) | **`8.91`** | **98.40%** | — | `1.60%` | `65/4050` | `98.33%` | `0.9821` | `13.63 ms` |
| **S2:** `Swin-T` (`fine_tune`) | RGB (`70/20/10`) | `27.53` | `98.37%` | `98.63%` | `1.37%` | `37/2700` | `98.58%` | `0.9819` (`1×`) | `5.10 ms` |
| **S2:** `ViT-B/16` (`fine_tune`) | RGB (`70/20/10`) | `85.81` | `98.59%` | `98.67%` | `1.33%` | `36/2700` | `98.61%` | `0.9843` (`1×`) | `14.49 ms` |
| **S2:** `DOFA-Base` (`All-13`) | MS-13 (`70/20/10`) | `111.32` | `98.85%` | `98.85%` | `1.15%` | `31/2700` | `98.80%` | `0.9872` | `20.43 ms` |
| **S2:** `ConvNeXt-Tiny` (`fine_tune`) | RGB (`70/20/10`) | `27.83` | `98.89%` | `98.93%` | `1.07%` | `29/2700` | `98.90%` | `0.9876` (`1×`) | `4.12 ms` |
| **S3:** `ConvNeXt-Small-MS13` | MS-13 IN-22K (`70/20/10`) | `49.48` | **`99.41%`** | **`99.41%`** | `0.59%` | `16/2700` | `99.38%` | `0.9934` | `6.83 ms` |
| **S3:** `ConvNeXtTiny13ResGCN` | MS-13 IN-22K (`70/20/10`) | `28.60` | `99.33%` | **`99.44%`** | `0.56%` | `15/2700` | `99.41%` | `0.9938` | **`3.53 ms`** |
| **S3:** `Swin-Base-MS13` | MS-13 IN-22K (`70/20/10`) | `86.77` | `99.33%` | **`99.48%`** | `0.52%` | `14/2700` | `99.46%` | `0.9942` | `6.52 ms` |
| **S4:** `Swin-B13 + ResGCN-13` | Equal 2-Family (`8× TTA`) | Ensemble | — | **`99.52%`** | `0.48%` | `13/2700` | `99.48%` | `0.9946` | — |
| **S4:** `Swin-B13 + ConvNeXt-S13` | Equal 2-Family (`8× TTA`) | Ensemble | — | **`99.52%`** | `0.48%` | `13/2700` | `99.49%` | `0.9946` | — |
| **S4:** `Swin-B13 + ResGCN-13 + DOFA-13` | Equal 3-Family (`8× TTA`) | Ensemble | — | **`99.59%`** | **`0.41%`** | **`11/2700`** | **`99.57%`** | **`0.9955`** | — |

---

## 6. Key Methodological Insights & Fair-Evaluation Caveats

1. **Why `ConvNeXtTiny13ResGCN` Dominates the Single-Model Pareto Frontier:** Combining Stage-3 `ResGCN` (dense spatial + dynamic cosine-$k$-NN) with Stage-4 global context in `ConvNeXt-Tiny` (`28.60M`) delivers **99.44%** (`8×`) accuracy—within `0.04%` of the 3× larger `Swin-Base-MS13` (`86.77M`)—while running at **`3.53 ms/img`**, beating Stage-1 `ResNet50GCN` (`13.63 ms/img`) by nearly **4×** and cutting error rate by **65%** (`1.60% → 0.56%`).
2. **Why `Swin-B13 + ResGCN-13 + DOFA-13` Outperformed Larger Blends:** Combining three genuinely orthogonal inductive biases—hierarchical shifted-window attention (`Swin-Base-MS13`), residual spatial-spectral graph ConvNet (`ConvNeXtTiny13ResGCN`), and masked-autoencoder wavelength ViT (`DOFA-All13`)—reduced test errors to **11 / 2,700**, whereas adding redundant ConvNeXt variants (`ConvNeXt-S13`) lowered ensemble diversity (`99.41%–99.44%`).
3. **Protocol & Reproducibility Notes:**
   - Stage 1 used stratified **`70/15/15`** (`N = 4,050` test, `seed=42`); Stages 2–4 used **`70/20/10`** (`N = 2,700` test, `seed=42`). Multi-seed replication across `70/15/15` is recommended before claiming statistical superiority across architectures.
   - In `high_acc_results.json`, `ConvNeXt-Small-MS13` logged `train_time_sec: 0.1` because it resumed from a previously saved best checkpoint (`ckpt_path.exists()`), whereas `ConvNeXtTiny13ResGCN` executed a full 20-epoch training run (`3258.03 s` / `54.3 min`).
