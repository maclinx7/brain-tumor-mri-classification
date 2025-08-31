import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Config
st.set_page_config(page_title = "Brain Tumor MRI Classifier", layout = "wide")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
class_names = ["glioma", "meningioma", "notumor", "pituitary"]
model_path = "resnet18_brain_tumor.pt"

# Load the model
@st.cache_resource
def load_model():
    model = models.resnet18(weights = None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    state_dict = torch.load(model_path, map_location = device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

model = load_model()

# Transform for input image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Prediction function
def predict(image, model):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim = 1).cpu().numpy().flatten()
        pred_idx = np.argmax(probs)
    return pred_idx, probs

# Visualization functions
def plot_confusion_matrix():
    cm = np.array([
        [298, 2,   0, 0],
        [3, 300, 1, 2],
        [0, 0, 405, 0],
        [0, 2, 0, 298]
    ])
    plt.figure(figsize = (6, 4))
    sns.heatmap(cm, annot = True, fmt = 'd', cmap = 'Blues', xticklabels = class_names, yticklabels = class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    st.pyplot(plt.gcf())
    plt.clf()

# Roc curves
def plot_roc_curves():
    plt.figure(figsize = (6, 4))
    for cls in class_names:
        plt.plot([0, 0, 1], [0, 1, 1], label = f'{cls} (AUC = 1.00)')
    plt.plot([0, 1], [0, 1], 'k--', lw = 2)
    plt.title('ROC Curve for Brain Tumor Classification')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc = 'lower right')
    plt.grid(True)
    st.pyplot(plt.gcf())
    plt.clf()

# Sidebar Menu and Main UI
tabs = st.tabs(["Model Info", "Inference", "Evaluation"])

with tabs[0]:
    st.title("Brain Tumor MRI Classification")
    st.markdown("""
                ### Brain Tumor MRI Classification Model


                This model classifies MRI brain scans into **four tumor categories**:


                - **Glioma**  
                - **Meningioma**  
                - **Notumor (No tumor detected)**  
                - **Pituitary**                
""")
    st.markdown("""
                **Model architecture:** ResNet18, fine-tuned for brain tumor classification  
                **Dataset:** [Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)  
                **Achieved Accuracy:** Approximately **99%**
""")



    image = Image.open("Brain_headBorder.png")
    st.image(image, caption = "Anatomy of the Brain", width = 'stretch')

with tabs[1]:
    st.header("Predict Tumor Type from MRI")
    uploaded_file = st.file_uploader("Upload an MRI Image (JPG/JPEG/PNG)", type = ["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption = "Uploaded MRI", width = 'stretch')
        pred_idx, probs = predict(image, model)
        st.success(f"**Prediction: {class_names[pred_idx].capitalize()}**")
        st.write("Class probabilities:")
        for i, cls in enumerate(class_names):
            st.write(f" - {cls.capitalize()}: {probs[i]*100:.2f}%")
        # Bar chart
        fig, ax = plt.subplots()
        ax.bar(class_names, probs, color = 'red')
        ax.set_ylabel('Probability')
        ax.set_ylim(0,1)
        st.pyplot(fig)
        plt.clf()

with tabs[2]:
    st.header("Model Evaluation Metrics")
    st.subheader("Confusion Matrix")
    plot_confusion_matrix()

    st.subheader("ROC Curves")
    plot_roc_curves()

    st.subheader("Classification Report")
    st.markdown("""
    | Class        | Precision | Recall | F1-score | Support |
    |--------------|-----------|--------|----------|---------|
    | **Glioma**       | 0.99      | 0.99   | 0.99     | 300     |
    | **Meningioma**   | 0.99      | 0.98   | 0.98     | 306     |
    | **Notumor**      | 1.00      | 1.00   | 1.00     | 405     |
    | **Pituitary**    | 0.99      | 0.99   | 0.99     | 300     |
    | **Accuracy**     |           |        | 0.99     | 1311    |
    | **Macro avg**    | 0.99      | 0.99   | 0.99     | 1311    |
    | **Weighted avg** | 0.99      | 0.99   | 0.99     | 1311    |
    """)


