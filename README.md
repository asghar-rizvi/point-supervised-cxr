# How Close Can Ten Point Clicks Get to Full Lung Masks? 
## Evaluating Sparse Point Supervision and Validation Dynamics on Chest Radiographs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25154792.svg)](https://doi.org/10.5281/zenodo.25154792)[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

**Author:** Asghar Qamber Rizvi  
**Email:** asgharqamberrozvi@gmail.com  
**Preprint / Technical Report:** [Zenodo Record (DOI: 10.5281/zenodo.25154792)](https://doi.org/10.5281/zenodo.25154792)

---

## 1. Executive Summary

Dense manual segmentation of pulmonary parenchyma on chest radiographs (CXRs) is clinically prohibitive, while existing weakly supervised semantic segmentation (WSSS) benchmarks routinely rely on hidden, fully dense ground-truth masks on validation splits for early stopping and hyperparameter tuning. 

This study investigates two primary research questions:
1. **Sample Efficiency:** How close can ten point clicks per image (5 foreground, 5 background; ~0.0038% of image pixels) get to the upper performance bound established by 100% dense pixel-level supervision?
2. **Clinical Validation Realism:** Can model selection and early stopping be reliably driven solely by held-out sparse validation clicks, eliminating the deployment contradiction of requiring dense masks to train weak learners?

Across 704 verified radiographs from the Shenzhen No. 3 People's Hospital and Montgomery County cohorts evaluated across three simulated clinical annotator seeds, **ten clicks recover 97.6% of the fully supervised Dice ceiling (0.9422 vs. 0.9646)**. Furthermore, monitoring training with **10 held-out validation clicks yields a checkpoint within 0.0024 Dice of an oracle dense monitor**, proving that dense validation sets are unnecessary for point-supervised thoracic segmentation.

---

## 2. Experimental Results & Visualizations

### Publication Summary Figure
The figure below compiles the primary scientific contributions: (A) benchmark comparison across annotator seeds, (B) training and validation dynamics across 50 epochs, and (C) qualitative ground truth vs. predicted boundary overlays.

![Publication Summary](results/cxr_publication_figure_final.png)

### Quantitative Benchmark (105 Unseen Test Radiographs)
All models utilize a **ResNet-34 U-Net** backbone initialized with ImageNet weights, trained at $512 \times 512$ resolution with AdamW ($\text{lr}=10^{-4}$, cosine annealing to $10^{-6}$) for 50 epochs. Point-supervised metrics are reported as $\text{Mean} \pm \text{Std}$ across three independent simulated annotator seeds (`42`, `1337`, `2024`).

| Supervision Regime | Selection Criterion | Supervision Cost | Test Dice ($\uparrow$) | Test IoU ($\uparrow$) | Sensitivity ($\uparrow$) | Specificity ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fully Supervised Ceiling** | Oracle Dense Val Dice | 100% Pixels ($262\text{k}$ px) | **0.9646** | **0.9316** | 0.9561 | **0.9908** |
| **Point-Supervised (pfCE)** | Oracle Dense Val Dice | 10 Clicks (~10 px) | 0.9446 ± 0.0034 | 0.8951 ± 0.0061 | 0.9563 ± 0.0021 | 0.9762 ± 0.0022 |
| **Point-Supervised (pfCE)** | **Sparse Val Click Loss** | **10 Clicks (~10 px)** | **0.9422 ± 0.0051** | **0.8908 ± 0.0090** | 0.9505 ± 0.0019 | 0.9766 ± 0.0030 |
| **Point-Supervised (pfCE)** | Final Epoch (No Stopping)| 10 Clicks (~10 px) | 0.9440 ± 0.0030 | 0.8940 ± 0.0053 | **0.9597 ± 0.0029** | 0.9744 ± 0.0033 |

**Key Metric Observations:**
* **97.6% ceiling recovery:** 10 clicks close virtually the entire performance gap to full supervision ($0.9422$ vs $0.9646$).
* **Sparse Validation Penalty:** Selecting checkpoints via 10 held-out clicks penalizes Dice by only **0.0024** (0.25% relative drop), which lies within cross-annotator variance ($\pm 0.0051$).
* **Absence of Point Memorization:** Unlike remote sensing domains where point-supervised models suffer severe late-epoch degradation, CXR segmentation remains stable through epoch 50 due to strong radiographic contrast (radiolucent air vs. radiopaque ribcage/mediastinum).

---

## 3. Dataset Audit & Click Simulation

### Dataset Cohort & Split Design
The experimental cohort unifies two canonical chest radiograph benchmarks (704 total scans):
* **Shenzhen Hospital Cohort:** 566 paired scans ($396$ Train / $85$ Val / $85$ Test).
* **Montgomery County Cohort:** 138 paired scans ($97$ Train / $21$ Val / $20$ Test; left/right masks unified).

Splits are strictly stratified by cohort and **verified patient-disjoint** (zero scan leakage). The lung area fraction is consistently distributed across splits (Train: $25.3\%$, Val: $25.0\%$, Test: $25.9\%$).

![Dataset Audit](results/cxr_phase1_dataset_audit.png)

### Simulated Clinical Annotator Protocol
To realistically simulate manual human interaction without introducing unprincipled label noise:
* **Foreground clicks ($N=5$):** Uniformly sampled from within the true lung parenchyma, constrained by an exclusion buffer $b=3$ pixels away from the visceral pleura to avoid edge ambiguities.
* **Background clicks ($N=5$):** Sampled outside the lung fields, avoiding ambiguous diaphragmatic and cardiomediastinal transition borders.
* **Annotator Variation:** Evaluated across three random seeds representing independent clinical annotators.

![Simulated Clicks](results/cxr_phase2_simulated_clicks.png)

---

## 4. Methodology

### Partial Focal Cross-Entropy Loss
Let $\Omega$ denote the spatial lattice of image $I \in \mathbb{R}^{H \times W}$, and let $\Omega_s \subset \Omega$ denote the sparse subset of annotated coordinates ($|\Omega_s| = 10$). The network outputs a continuous probability map $\hat{Y} = \sigma(f_\theta(I))$. 

Supervision is restricted strictly to $\Omega_s$ using Partial Focal Cross-Entropy ($\text{pfCE}$):

$$
\mathcal{L}_{\text{pfCE}}(\theta) = -\frac{1}{|\Omega_s|} \sum_{i \in \Omega_s} \alpha_t (1 - p_{t,i})^\gamma \log(p_{t,i})
$$

where $`p_{t,i} = \hat{Y}_i`$ if $`Y_i = 1`$, and $`p_{t,i} = 1 - \hat{Y}_i`$ if $`Y_i = 0`$. In our benchmark, $\gamma = 2.0$ and $\alpha = 0.5$. Unannotated coordinates $\Omega \setminus \Omega_s$ generate exactly zero backpropagation gradient.

### Sparse Validation Monitor
During training, the validation split is evaluated solely on its own held-out sparse coordinates $\Omega_v$:

$$
\mathcal{L}_{\text{val\_sparse}} = -\frac{1}{|\Omega_v|} \sum_{j \in \Omega_v} \left[ Y_j \log(\hat{Y}_j) + (1 - Y_j) \log(1 - \hat{Y}_j) \right]
$$

Model weights $\theta^*$ are checkpointed at the minimum $`\mathcal{L}_{\text{val\_sparse}}`$, establishing a fully realistic, leak-proof deployment pipeline.
---

## 5. Strict Scientific Boundaries

To uphold clinical and academic integrity, the following negative constraints and limitations must be emphasized:
1. **Domain Boundary:** These results reflect high-contrast, two-dimensional projection radiography where physical attenuation differences between air and bone provide a strong structural prior. These findings **cannot and should not** be extrapolated to low-contrast 3D modalities (e.g., ill-defined hepatic lesions on CT or diffuse glioblastoma margins on brain MRI).
2. **Sentinel Supervision:** We do not claim that sparse held-out clicks improve segmentation accuracy; they merely provide an unbiased, annotation-efficient stopping criterion.
3. **Clinical Utility:** Point supervision does not make dense annotation obsolete. Sub-millimeter boundary delineation remains essential for surgical resection planning and stereotactic radiotherapy.

---

## 6. Repository Layout

```text
├── README.md                                # Project documentation and benchmark audit
├── LICENSE                                  # MIT open-source license
├── requirements.txt                         # Python runtime dependencies
├── point_supervised_cxr_segmentation.ipynb  # End-to-end reproducible Jupyter notebook
└── results/
    ├── cxr_phase1_dataset_audit.png         # Split verification & area fraction distributions
    ├── cxr_phase2_simulated_clicks.png      # 10-click simulation visualization
    └── cxr_publication_figure_final.png     # Final 3-panel publication figure
```

---

## 7. Quickstart & Reproducibility

### Running in Google Colab (Recommended)
1. Open [`point_supervised_cxr_segmentation.ipynb`](point_supervised_cxr_segmentation.ipynb) directly in Google Colab.
2. Select **Runtime > Change runtime type > GPU** (T4 or A100).
3. Upload your `kaggle.json` API token when prompted to fetch the `nikhilpandey360/chest-xray-masks-and-labels` dataset.
4. Run all cells sequentially. The assertions embedded in each cell verify split integrity, click coordinates, and evaluation metrics automatically.

### Local Installation
```bash
# Clone repository
git clone https://github.com/<your-username>/point-supervised-cxr.git
cd point-supervised-cxr

# Setup virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook point_supervised_cxr_segmentation.ipynb
```

---

## 8. Citation

If you find this codebase or benchmark methodology useful for your research, please cite our technical report:

```bibtex
@techreport{rizvi2026cxrpoint,
  author      = {Rizvi, Asghar Qamber},
  title       = {From Clicks to Contours: Extreme Point-Supervision and the Sparse Validation Paradigm in Chest Radiograph Segmentation},
  institution = {Zenodo},
  year        = {2026},
  month       = {December},
  doi         = {10.5281/zenodo.25154792},
  url         = {https://doi.org/10.5281/zenodo.25154792}
}
```

---

## 9. Acknowledgements & Data Sources
* **Shenzhen Hospital CXR Dataset:** National Library of Medicine, NIH & Shenzhen No. 3 People's Hospital, Guangdong Medical College, China.
* **Montgomery County CXR Dataset:** Department of Health and Human Services, Montgomery County, Maryland, USA.
* Consolidated benchmark mirrors made accessible via [Kaggle](https://www.kaggle.com/datasets/nikhilpandey360/chest-xray-masks-and-labels).
