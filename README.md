# How Close Can Ten Point Clicks Get to Full Lung Masks? 
## Evaluating Sparse Point Supervision and Model Selection on Chest Radiographs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25154791.svg)](https://doi.org/10.5281/zenodo.25154791)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

**Author:** Asghar Qamber Rizvi  
**Email:** asgharqamberrozvi@gmail.com  
**Preprint / Technical Report:** [Zenodo Record (DOI: 10.5281/zenodo.25154791)](https://doi.org/10.5281/zenodo.25154791)

---

## 1. Executive Summary

Dense manual segmentation of pulmonary parenchyma on chest radiographs (CXRs) is costly, while weakly supervised semantic segmentation (WSSS) workflows often still rely on dense ground-truth masks on validation splits for early stopping and model selection.

This study investigates two empirical questions:
1. **Sample Efficiency:** How close can ten simulated point clicks per image (5 foreground, 5 background; ~0.0038% of image pixels) get to the upper bound established by 100% dense pixel-level supervision?
2. **Checkpoint Selection:** When dense validation masks are unavailable, how does checkpoint selection via held-out validation clicks compare with oracle dense validation and simply using the final epoch?

Across 704 radiographs from the Shenzhen No. 3 People's Hospital and Montgomery County cohorts evaluated over three runs (seeds `42`, `1337`, `2024`), **ten simulated clicks reach 97.7% of the fully supervised Dice ceiling (0.942 ± 0.005 vs. 0.964 ± 0.000)**. In this high-contrast setting, training was stable enough that checkpoint selection via validation clicks (`0.942 ± 0.005`), dense validation masks (`0.945 ± 0.003`), and the final epoch (`0.944 ± 0.003`) all yielded nearly identical results.

---

## 2. Experimental Results & Visualizations

### Model Selection Comparison & Qualitative Overlay
![Model Selection Comparison](results/barchart.png)

![Qualitative Lung Segmentation](results/comparisions.png)

### Quantitative Benchmark (105 Unseen Test Radiographs)
All models utilize a **ResNet-34 U-Net** backbone initialized with ImageNet weights, trained at $512 \times 512$ resolution with AdamW ($\text{lr}=3\times10^{-4}$, weight decay $10^{-4}$, batch size 16, 3-epoch linear warmup, and cosine decay) for 50 epochs. All rows report $\text{Mean} \pm \text{Std}$ over three runs (seeds `42`, `1337`, `2024`), computed from pixel counts pooled across all 105 test images.

| Supervision Regime | Selection Criterion | Supervision Cost | Test Dice ($\uparrow$) | Test IoU ($\uparrow$) | Sensitivity ($\uparrow$) | Specificity ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fully Supervised Ceiling** | Oracle Dense Val Dice | 100% Pixels ($262\text{k}$ px) | **0.964 ± 0.000** | **0.931 ± 0.001** | 0.955 ± 0.001 | **0.991 ± 0.000** |
| **Point-Supervised (pfCE)** | Oracle Dense Val Dice | 10 Clicks (~10 px) | 0.945 ± 0.003 | 0.895 ± 0.006 | 0.956 ± 0.002 | 0.976 ± 0.002 |
| **Point-Supervised (pfCE)** | **Validation Click Loss** | **10 Clicks (~10 px)** | **0.942 ± 0.005** | **0.891 ± 0.009** | 0.950 ± 0.002 | 0.977 ± 0.003 |
| **Point-Supervised (pfCE)** | Final Epoch (No Stopping) | 10 Clicks (~10 px) | 0.944 ± 0.003 | 0.894 ± 0.005 | **0.960 ± 0.003** | 0.974 ± 0.003 |

**Key Metric Observations:**
- **97.7% ceiling recovery:** 10 simulated clicks recover 97.7% of the fully supervised Dice (`0.9422` vs. `0.9643`).
- **Minimal selection gap:** The three checkpoint rules differ by at most **0.0024 Dice**, which is smaller than the cross-run standard deviation of the click-selected model (`± 0.005`).
- **No observed late-epoch degradation:** Unlike our separate aerial building-footprint study where performance degraded in late training, lung segmentation remained stable through epoch 50.

---

## 3. Dataset Audit & Click Simulation

### Dataset Cohort & Split Design
The experimental cohort unifies two canonical chest radiograph benchmarks (704 total scans):
- **Shenzhen Hospital Cohort:** 566 paired scans ($396$ Train / $85$ Val / $85$ Test).
- **Montgomery County Cohort:** 138 paired scans ($97$ Train / $21$ Val / $20$ Test; left/right masks unified).

Splits are strictly stratified by cohort and **verified patient-disjoint** (zero scan leakage). The lung area fraction is consistently distributed across splits (Train: $25.3\%$, Val: $25.0\%$, Test: $25.9\%$).

![Dataset Audit](results/cxr_phase1_dataset_audit.png)

### Simulated Click Protocol
Clicks were **simulated from ground-truth masks rather than drawn by a clinician**:
- **Foreground clicks ($N=5$):** Uniformly sampled from within the true lung mask after a 3-pixel erosion ($b=3$) away from the pleural border.
- **Background clicks ($N=5$):** Uniformly sampled outside the lung mask after a 3-pixel dilation.
- **Variation across runs:** Three click samples were generated, each paired with a different training seed (`42`, `1337`, `2024`).

![Simulated Clicks](results/cxr_phase2_simulated_clicks.png)

---

## 4. Methodology

### Partial Focal Cross-Entropy Loss
Let $\Omega$ denote the spatial lattice of image $I \in \mathbb{R}^{H \times W}$, and let $\Omega_s \subset \Omega$ denote the sparse subset of annotated coordinates ($\vert{}\Omega_s\vert{} = 10$). The network outputs a continuous probability map $\hat{Y} = \sigma(f_\theta(I))$.

Supervision is restricted strictly to $\Omega_s$ using Partial Focal Cross-Entropy ($\text{pfCE}$):

$$\mathcal{L}_{\text{pfCE}}(\theta) = -\frac{1}{\vert{}\Omega_s\vert{}} \sum_{i \in \Omega_s} \alpha_t (1 - p_{t,i})^\gamma \log(p_{t,i})$$

where $p_{t,i} = \hat{Y}_i$ for $Y_i = 1$, and $p_{t,i} = 1 - \hat{Y}_i$ for $Y_i = 0$. In our benchmark, $\gamma = 2.0$ and $\alpha = 0.5$. Unannotated coordinates $\Omega \setminus \Omega_s$ generate zero gradient.

### Validation Click Loss
Validation clicks $\Omega_v$ are simulated in the same way and evaluated with the same partial focal loss to select the minimum-loss checkpoint $\theta^*$.

---

## 5. Limitations
1. **Simulated clicks:** Clicks are sampled from dense masks, so they are free of human labelling errors and may not reflect how a clinician would click.
2. **Task scope:** Only one architecture (ResNet-34 U-Net), one split of two datasets, and one high-contrast 2D task were evaluated. Results should not be generalized to low-contrast lesions or 3D modalities without further testing.
3. **Pixel reduction vs. time:** Labelling ~0.0038% of pixels is a measure of pixel supervision density, not clinical annotation time.

---

## 6. Repository Layout

```text
├── README.md                                # Project documentation and benchmark results
├── LICENSE                                  # MIT open-source license
├── requirements.txt                         # Python runtime dependencies
├── point_supervised_cxr_segmentation.ipynb  # End-to-end reproducible Jupyter notebook
├── cxr_report_v2.pdf                        # Revised technical report (replace filename if different)
└── results/
    ├── barchart.png                         # Test Dice comparison across selection rules
    ├── comparisions.png                     # Qualitative input, ground truth, and supervised overlay
    ├── cxr_phase1_dataset_audit.png         # Split verification & area fraction distributions
    └── cxr_phase2_simulated_clicks.png      # 10-click simulation visualization
