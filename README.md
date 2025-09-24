# 🦴 Human Bone Fracture Classification with Attention-EfficientNet

This project implements a deep learning pipeline for **multi-class bone fracture detection** using the [Human Bone Fractures Multi-modal Image Dataset (HBFMID)](https://www.kaggle.com/datasets/jockeroika/human-bone-fractures-image-dataset?resource=download).

It leverages **EfficientNet-B4 with an attention mechanism** and a **hybrid focal + cross-entropy loss** to improve performance on highly imbalanced fracture classes.

---

## 📂 Dataset

The dataset contains X-ray images of **10 categories**:

* Comminuted
* Greenstick
* Healthy
* Linear
* Oblique Displaced
* Oblique
* Segmental
* Spiral
* Transverse Displaced
* Transverse

👉 Download dataset from Kaggle:
[Human Bone Fractures Image Dataset](https://www.kaggle.com/datasets/jockeroika/human-bone-fractures-image-dataset?resource=download)

Expected directory structure:

```
Human Bone Fractures Multi-modal Image Dataset (HBFMID)/
└── Bone Fractures Detection/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    ├── test/
    │   ├── images/
    │   └── labels/
    └── data.yaml
```

---

## ⚙️ Features

* **Custom PyTorch Dataset** for loading images + labels
* **Data Augmentation** (random flips, color jitter, affine transforms)
* **EfficientNet-B4 Backbone** with added **attention gate**
* **Hybrid Loss Function**: Weighted CrossEntropy + Focal Loss
* **Class Rebalancing** with enhanced weights
* **Training Utilities**: Early Stopping, LR Scheduler, Gradient Clipping
* **Evaluation**: Confusion Matrix, Error Analysis, Attention Maps

---

## 🛠 Installation

Install the required dependencies:

```bash
pip3 install torch torchvision torchaudio
pip3 install scikit-learn seaborn opencv-python pillow matplotlib pyyaml
```

---

## 🚀 Training

1. Set dataset path in notebook:

```python
root_path = r'C:\path\to\Human Bone Fractures Multi-modal Image Dataset (HBFMID)\Bone Fractures Detection'
```

2. Run training:

```python
model, history = train_model(model, criterion, optimizer, scheduler, NUM_EPOCHS)
```

3. The best model is automatically saved as:

```
best_model.pth
```

---

## 📊 Results

### Training & Validation Curves

* Training accuracy: \~98%
* Validation accuracy: **96–97% (best)**
* Early stopping used to prevent overfitting

### Confusion Matrix & Error Analysis

* Strong performance across majority classes
* Some confusion between **Comminuted** and **Transverse Displaced** fractures
* Critical error analysis included

---

## 🔍 Evaluation

To evaluate on the **test set**:

```python
model.load_state_dict(torch.load('best_model.pth'))
predictions, true_labels, probabilities, attentions = evaluate_model(model, test_loader)
```

Outputs:

* Classification Report (Precision, Recall, F1)
* Confusion Matrix
* Error Heatmaps
* Critical Error Pair Analysis

---

## 📖 References

* Dataset: [Kaggle – Human Bone Fractures Image Dataset](https://www.kaggle.com/datasets/jockeroika/human-bone-fractures-image-dataset?resource=download)
* Model backbone: [EfficientNet (Tan & Le, 2019)](https://arxiv.org/abs/1905.11946)
* Focal Loss: [Lin et al., 2017](https://arxiv.org/abs/1708.02002)
