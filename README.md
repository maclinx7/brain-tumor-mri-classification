# Brain Tumor MRI Classification

## Project Overview

This project presents an interactive Streamlit web app for classifying brain tumor types from MRI scans. The model classifies MRI images into four categories: **Glioma**, **Meningioma**, **Notumor (No tumor detected)**, and **Pituitary** tumors.

The core deep learning model is a fine-tuned ResNet18 trained on the Brain Tumor MRI Dataset from Kaggle, achieving approximately **99% accuracy**.

---

## Features

- **Upload and predict:** Upload brain MRI images and get instant tumor type predictions with probability distributions.
- **Performance Visualization:** Confusion matrix, ROC curves, and classification report for model evaluation.
- **Informative UI:** Anatomy diagrams and detailed model information for better understanding.

---

## Technology Stack

- Python 3.8+
- Streamlit for interactive web app UI
- PyTorch & torchvision for deep learning model
- scikit-learn for evaluation metrics
- Matplotlib and Seaborn for plotting
- Pillow for image processing

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- GPU (Optional)

### Installation

1. Clone the repository:

```bash
git clone https://github.com/maclin-oss/brain-tumor-mri-classification.git
```
```bash
cd brain-tumor-mri-classification
```


2. Create and activate a virtual environment:

```bash
python -m venv venv
```
```bash
source venv/bin/activate
```


3. Install dependencies:

```bash
pip install -r requirements.txt
```


4. Place the trained model weights (`resnet18_brain_tumor.pt`) in the project directory.

### Running the App

```bash
streamlit run app.py
```


## Dataset

The dataset is [Brain Tumor MRI Dataset from Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

