# 3D Printing Defect Detection with EfficientNetV2M

**IDAT7215 · Topic 4 · Python-Based Transfer Learning for 3D Printed Object Defect Detection**

This repository documents the EfficientNetV2M component of the course project. It reproduces the transfer learning setup of Ahsan et al. (2024) for classifying images as defective or normal, diagnoses an input scaling issue, and evaluates **MSAF-EfficientNetV2M**, a multi-scale adaptive fusion model for combining global and local feature responses. [Reference paper](https://www.sciencedirect.com/science/article/pii/S095741742401159X)

On Study Three with SGD, MSAF increased mean test accuracy from **84.14% to 94.17%** (+10.03 percentage points) over the input-corrected baseline. With Adam on the same dataset, MSAF detected all 153 defective test images in each of three training runs. [Three-seed summary](paper_results/three_seed_test_summary.csv) · [Per-run test results](innovation/results/test.csv)

## 1. Reproduction and input correction

The original notebook divides RGB pixel values by 255 before passing them to the model. Keras EfficientNetV2M also scales inputs internally by default and expects floating-point pixel values in `[0, 255]`. Applying both steps compresses the range of values entering the backbone. The original-setting reproduction (**A**, seed 42) predicted every test image as normal across all three studies and optimizers, giving 0% defect recall. [Original notebook](https://github.com/mahsan2/AM3d/blob/main/basic_algorithm.ipynb) · [Keras preprocessing documentation](https://keras.io/api/applications/efficientnet_v2/efficientnet_v2_models/#efficientnetv2m-function)

The corrected baseline (**B**) feeds `[0, 255]` RGB floats to the same frozen ImageNet backbone and retains the original 4 × 4 average pooling and classifier architecture. A matched Adam run on Study Three (seed 42) raised test accuracy from 50.49% to 99.03% by correcting the input range alone. The architecture experiments use this corrected input range throughout and measure the effect of the proposed architecture against B. [Baseline code](train.py) · [Input-scale control results](augmentation_study/test.csv) · [Architecture experiments](innovation/run.py)

## 2. MSAF-EfficientNetV2M

The baseline pools a single 4 × 4 window from the final 7 × 7 feature map because the pooling stride is 4 and the layer uses valid padding. MSAF uses the full spatial extent at three depths to combine fine texture and edge responses with coarser shape information.

| Backbone layer | Feature map | Role in the design |
| --- | --- | --- |
| `block3e_add` | 28 × 28 × 80 | Fine textures and edges |
| `block5n_add` | 14 × 14 × 176 | Intermediate structures |
| `top_activation` | 7 × 7 × 1,280 | Coarse shape and high-level features |

At each scale, global average pooling (GAP) summarizes the overall response, and global max pooling (GMP) retains strong local responses. After separate layer normalization without trainable scale or offset, a sigmoid gate takes both vectors and predicts a single GMP weight `g` for the input image. The fused vector is `(1 - g) × GAP + g × GMP`, using the normalized vectors. Each gate starts at `g = 0.5`. The three fused vectors form a 1,536-dimensional input to a 64-unit ReLU layer, dropout (0.5), and a two-class softmax. The full model adds 19,459 trainable parameters over B, including 3,075 for the gates. [Model implementation](innovation/run.py) · [Parameter counts](innovation/results/inference_benchmark.csv)

```mermaid
flowchart TD
    X["224 × 224 RGB image"] --> P["Frozen EfficientNetV2M backbone"]
    P --> L1["Shallow features · 28 × 28 × 80"]
    P --> L2["Intermediate features · 14 × 14 × 176"]
    P --> L3["Deep features · 7 × 7 × 1,280"]
    L1 --> G1["Adaptive GAP/GMP fusion"]
    L2 --> G2["Adaptive GAP/GMP fusion"]
    L3 --> G3["Adaptive GAP/GMP fusion"]
    G1 --> C["Concatenate to 1,536 features"]
    G2 --> C
    G3 --> C
    C --> D["Dense · 64 units · ReLU"]
    D --> R["Dropout · 0.5"]
    R --> S["Two-class softmax"]
```

*Figure 1. MSAF-EfficientNetV2M architecture. Each of the three feature scales has its own learned pooling gate.*

## 3. Data and evaluation protocol

Studies One and Two use the paper authors' public datasets. Study Three uses the Kaggle 3D Printer Defected Dataset (version 1). [Authors' dataset snapshot](https://github.com/mahsan2/AMdataset/tree/52fe75dec70c1e8046493b4e3256f8f752a4d39d) · [Kaggle dataset](https://www.kaggle.com/datasets/justin900429/3d-printer-defected-dataset)

| Study | Image source | Defective / normal | Train / validation / test | Batch size | Epochs |
| --- | --- | ---: | ---: | ---: | ---: |
| One | Original cylinder images | 136 / 135 | 189 / 27 / 55 | 8 | 30 |
| Two | Author-provided augmented images | 947 / 2,070 | 2,111 / 308 / 598 | 50 | 50 |
| Three | Kaggle printer images | 759 / 798 | 1,089 / 159 / 309 | 30 | 30 |

All images are decoded with OpenCV, converted to RGB, and resized to 224 × 224. Within each study, all variants use the same image-level splits. The split procedure uses path-sorted images and two non-stratified draws with `random_state=42`, holding out 30% of images and allocating 66% of that holdout to the test set. The public Study One release available for this project contains one fewer normal image than the paper reports. The paper provides aggregate results, and the exact image assignments are unavailable.

B–F use a frozen ImageNet backbone, binary cross-entropy, a learning rate of 0.001, and final-epoch weights. The main comparison covers 135 runs (5 variants × 3 studies × 3 optimizers × 3 training seeds). The training seeds are 42, 43, and 44. The main runs use each study as provided, with no additional augmentation. Defect is the positive class for precision, recall, and F1. [Split manifests and baseline predictions](results_efficientnetv2m/) · [Separate augmentation study](augmentation_study/test.csv)

## 4. Test results

The paper column gives the published EfficientNetV2M test accuracy at its reported precision. A is the single-seed reproduction. B and F are means over the three training seeds on the same split for each study. The B → F change is computed from unrounded means.

| Study | Optimizer | Paper | Reproduction (A) | Corrected baseline (B) | MSAF (F) | B → F (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| One | Adam | 49% | 49.09% | 100.00% | 100.00% | +0.00 |
| One | SGD | 49% | 49.09% | 98.79% | 100.00% | +1.21 |
| One | RMSprop | 49% | 49.09% | 100.00% | 100.00% | +0.00 |
| Two | Adam | 67% | 66.89% | 99.83% | 100.00% | +0.17 |
| Two | SGD | 67% | 66.89% | 96.43% | 99.33% | +2.90 |
| Two | RMSprop | 67% | 66.89% | 99.78% | 100.00% | +0.22 |
| Three | Adam | 50% | 50.49% | 98.71% | 99.78% | +1.08 |
| Three | SGD | 50% | 50.49% | 84.14% | **94.17%** | **+10.03** |
| Three | RMSprop | 50% | 50.49% | 97.52% | 99.35% | +1.83 |

The table compares models under the same optimizer. When each variant selects its optimizer by mean validation defect F1, Study Three selects Adam for both B and F, and test defect recall rises from 98.26% to 100.00%. Study Two selects Adam for B and SGD for F, and test accuracy falls from 99.83% to 99.33%. [Validation-based optimizer selection](innovation/results/selected_summary.csv)

![Test confusion matrices for the corrected baseline and MSAF across all three studies](innovation/results/confusion_matrices.svg)

*Figure 2. Test confusion matrices for seed 42 using the validation-selected optimizer for each model. Rows show true labels, columns show predicted labels, and cells show image counts.*

The detailed tables report final-weight predictions for the training, validation, and test sets. The paper-style tables use seed 42 and approximate 95% confidence intervals for individual accuracies. The three-seed summary reports the mean and sample standard deviation across training runs on the fixed test set. [Paper-style tables](paper_results/paper_style_tables.md) · [Per-run metrics CSV](paper_results/all_metrics.csv) · [Three-seed summary CSV](paper_results/three_seed_test_summary.csv)

## 5. What the ablation shows

Study Three mean test accuracy over seeds 42, 43, and 44.

| Variant | Feature aggregation | Adam | SGD | RMSprop |
| --- | --- | ---: | ---: | ---: |
| B | Original 4 × 4 average pooling with corrected input | 98.71% | 84.14% | 97.52% |
| C | Final-layer GAP with layer normalization | 99.35% | **94.71%** | 99.03% |
| D | GAP at three scales with layer normalization | 99.46% | 94.61% | 99.35% |
| E | Three-scale GAP/GMP with fixed equal weights | 99.35% | 93.64% | 99.35% |
| F | Three-scale GAP/GMP with learned gates | **99.78%** | 94.17% | 99.35% |

B → C changes both pooling and normalization, so the experiment measures their combined effect. E → F isolates the learned gate. On Study Three, gating increased mean accuracy by 0.43 percentage points with Adam and 0.54 with SGD (from unrounded means) and left RMSprop accuracy unchanged. The simpler single-scale variant C achieved the highest mean accuracy with SGD. [Ablation comparisons](innovation/results/paired_ablation.csv)

![Adam ablation plots showing test accuracy and defect recall for variants A through F across all three studies](innovation/results/ablation.svg)

*Figure 3. Adam ablation across the three studies. A is the original single-seed reproduction. B–F are means across three training seeds, with error bars showing sample standard deviations.*

## 6. Interpretability and generalization

### Grad-CAM examples

The Grad-CAM comparison shows heatmaps from the corrected baseline's final feature map and all three MSAF branches on four Study Three test images. For `no_support_244.jpg`, the predicted defect probability rose from 0.041 for B to 0.9997 for F. The deep MSAF heatmap highlights the nozzle and print area in this example. Heatmap intensities are scaled within each branch and provide qualitative evidence. Quantitative localization would require pixel-level defect annotations. [Case identifiers and predicted probabilities](innovation/results/gradcam_three_cases.csv)

![Study Three Grad-CAM heatmaps showing the original images, the baseline's deep branch, and all three MSAF branches](innovation/results/gradcam_three.png)

*Figure 4. Defect-class Grad-CAM for Study Three with Adam and seed 42. Each row shows the same test image across all heatmaps.*

### Cross-dataset results and limitations

Cross-dataset transfer depended on the training domain. With training on Study One and evaluation on Study Three, defect recall fell from 82.35% for B to 18.53% for F. In the reverse direction, accuracy rose from 66.05% to 83.03%, while recall fell from 83.82% to 82.35%. [Cross-dataset results](innovation/results/cross_summary.csv)

The image-level splits contained no byte-identical duplicates across partitions, but different frames of the same print or augmented versions of the same source image could still appear across splits. The three training seeds reuse the same test images. The results describe performance on these splits, and generalization to unseen print jobs would require a grouped or independent test set. [Study Two split audit](innovation/results/two/data_audit.json)

## 7. Verify or reproduce the results

### Verify the saved predictions

Clone or download this repository, then run the following from its root with Python 3.12.

```bash
python main.py
```

The command audits 459 train, validation, and test prediction files and regenerates the result tables offline using the Python standard library and the saved predictions. The printed A/B/F rows are for seed 42. Use the three-seed CSV for the means reported above. [Verification entry point](main.py)

### Rerun training

In a fresh copy of the repository, create and activate a Python 3.12 virtual environment. The recorded environment used TensorFlow 2.18.0 and Keras 3.8.0. Asset preparation downloads the original images and ImageNet weights and checks them against the recorded hashes. [Dependency versions](requirements-lock.txt) · [Asset manifest](assets_manifest.csv)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py prepare
python main.py check-assets
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

```bash
python train.py --model EfficientNetV2M
python verify.py --model EfficientNetV2M
python innovation/run.py
python export_train_predictions.py --model EfficientNetV2M
python export_train_predictions.py --model innovation
python innovation/report.py
python main.py
```

`innovation/run.py` reuses completed training runs when the configuration and data match. To train B–F from scratch, move the B through F subdirectories out of `innovation/results/one/`, `innovation/results/two/`, and `innovation/results/three/` in the fresh copy before running the training commands. [Training and evaluation code](innovation/run.py) · [Baseline run files](results_efficientnetv2m/)

## References

- Ahsan, M. M., Raman, S., Liu, Y., & Siddique, Z. (2024). *Defect analysis of 3D printed object using transfer learning approaches*. Expert Systems with Applications, 253, 124293. [Article](https://www.sciencedirect.com/science/article/pii/S095741742401159X)
- Yang et al. (2020). *A Deep Learning-Based Surface Defect Inspection System Using Multiscale and Channel-Compressed Features*. [Article](https://ris.utwente.nl/ws/portalfiles/portal/232238288/Yang_2020_A_deep_learning_based_surface_defec.pdf)
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. [Article](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
