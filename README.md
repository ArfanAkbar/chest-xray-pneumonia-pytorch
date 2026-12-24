# Pneumonia Detection on Chest X-rays with PyTorch

Fine-tuning ImageNet-pretrained CNNs (ResNet-18, MobileNetV3, EfficientNet-B0) to detect pneumonia in pediatric chest X-rays, with Grad-CAM heatmaps to check whether the model looks at the lungs or at shortcuts such as text markers and image borders.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArfanAkbar/chest-xray-pneumonia-pytorch/blob/main/notebooks/colab_quickstart.ipynb)

## Why this project

Medical image classifiers often reach high accuracy for the wrong reasons, for example by learning hospital-specific artifacts instead of pathology. This project pairs a standard transfer learning baseline with Grad-CAM so that every prediction can be checked against image evidence.

## Dataset

[PneumoniaMNIST](https://medmnist.com/) from the MedMNIST v3 benchmark: 5,856 pediatric chest X-rays labelled normal or pneumonia, with official splits of 4,708 train, 524 validation and 624 test images. Images are used at 128 x 128 and resized to 224 x 224. The dataset downloads automatically on first run.

## Method

- **Backbones:** ImageNet-pretrained ResNet-18, MobileNetV3-Small and EfficientNet-B0 with a new classification head; grayscale images are repeated to three channels
- **Training:** AdamW, cosine learning-rate schedule, early stopping on validation AUC, class-weighted cross-entropy for the roughly 3:1 class imbalance
- **Augmentation:** small rotations, translations and scaling
- **Evaluation:** accuracy, macro F1, ROC AUC, sensitivity and specificity on the held-out test set
- **Interpretability:** Grad-CAM on the last convolutional block

## Results

Test set results (run the Colab notebook to reproduce):

| Model | Accuracy | AUC | F1 (macro) | Sensitivity | Specificity |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | 0.955 | 0.988 | 0.951 | 0.992 | 0.893 |
| MobileNetV3-Small | 0.950 | 0.991 | 0.946 | 0.987 | 0.889 |

Grad-CAM examples: `outputs/pneumoniamnist_resnet18/gradcam.png`

## Usage

```bash
pip install -r requirements.txt
python -m src.train --arch resnet18 --epochs 15
python -m src.train --arch mobilenet_v3_small --epochs 15
python -m src.gradcam --arch resnet18 --n 8
```

Other MedMNIST 2D datasets work with `--dataset`, for example `--dataset breastmnist` or `--dataset dermamnist`.

Run the tests (no downloads needed):

```bash
pytest -q
```

## Project structure

```
src/
  data.py      MedMNIST loaders and augmentation
  model.py     pretrained backbones with new heads
  train.py     training loop, early stopping, test evaluation
  metrics.py   accuracy, AUC, F1, sensitivity, specificity
  gradcam.py   Grad-CAM heatmaps
tests/         smoke tests on synthetic data
notebooks/     Colab quickstart
```

## References

- Yang et al., MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification, Scientific Data, 2023
- Kermany et al., Identifying medical diagnoses and treatable diseases by image-based deep learning, Cell, 2018
- Selvaraju et al., Grad-CAM: Visual explanations from deep networks via gradient-based localization, ICCV 2017

## Author

Arfan Akbar, Lecturer in Computer Science, Foundation University Islamabad
