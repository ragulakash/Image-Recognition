# Comparative Analysis of Machine Learning and Deep Learning Models for Image Classification

## Abstract

This project presents a comprehensive study on image classification performance across traditional Machine Learning (ML) and modern Deep Learning (DL) approaches. Using the **CIFAR-10** and **Chest X-ray Pneumonia** datasets, we implement and evaluate four distinct models: Support Vector Machine (SVM), Random Forest (RF), a Custom Convolutional Neural Network (CNN), and a Transfer Learning model based on MobileNetV2. Feature extraction techniques like HOG (Histogram of Oriented Gradients) and PCA (Principal Component Analysis) are employed for the ML models. The results demonstrate the superior ability of deep learning models, particularly transfer learning, in capturing complex patterns within medical imagery and natural scenes. An interactive dashboard is provided for real-time model comparison and analysis.

---

## 1. Introduction

Image classification remains a pivotal task in computer vision, with applications ranging from autonomous driving to medical diagnosis. This project aims to benchmark various classification algorithms to determine the most effective approach for different types of image data. Specifically, we focus on:
1.  **Natural Scene Classification**: Using the CIFAR-10 dataset.
2.  **Medical Diagnosis**: Detecting Pneumonia from Chest X-ray images.

By comparing traditional extracting-based methods with end-to-end deep learning, this study highlights the trade-offs between computational efficiency, model size, and accuracy.

## 2. Methodology

### 2.1 Dataset Preprocessing
All images are standardized before training:
-   **Resizing**: Images are resized to 128x128 pixels.
-   **Normalization**: Pixel values are scaled to the [0, 1] range.
-   **Splitting**: Data is divided into 70% Training, 15% Validation, and 15% Testing sets.

### 2.2 Feature Extraction (for ML Models)
-   **HOG (Histogram of Oriented Gradients)**: Used to capture shape and edge information.
-   **PCA (Principal Component Analysis)**: Applied to reduce the dimensionality of HOG features, retaining 95% of the variance to speed up training.

### 2.3 Models Implemented
1.  **Support Vector Machine (SVM)**:
    -   Kernel: RBF/Linear (tuned via GridSearch).
    -   Hyperparameters: C, Gamma.
2.  **Random Forest (RF)**:
    -   Ensemble of decision trees.
    -   Hyperparameters: Number of estimators, Maximum depth.
3.  **Custom CNN**:
    -   Architecture: 3 Convolutional blocks (Conv2D -> ReLU -> MaxPool) followed by Flatten, Dense, Dropout (0.5), and Output layers.
    -   Optimizer: Adam.
4.  **Transfer Learning (MobileNetV2)**:
    -   Pretrained on ImageNet.
    -   Feature Extraction Phase: Frozen base, trained custom head.
    -   Fine-tuning Phase: Unfrozen last 30 layers, trained with lower learning rate.

## 3. Project Structure

```
ML_PROJECT/
├── data/
│   ├── processed/          # Preprocessed tensors (.npy)
│   └── features/           # Extracted HOG-PCA features
├── models/                 # Saved models (.h5, .keras)
├── results/
│   ├── plots/              # Confusion matrices, ROC curves, training history
│   ├── results.csv         # Aggregated metrics for all models
│   └── *_metrics.json      # Individual model metrics
├── preprocess_datasets.py  # Data loading and preprocessing script
├── feature_extraction.py   # HOG and PCA extraction script
├── train_svm.py            # SVM training and evaluation
├── train_rf.py             # Random Forest training and evaluation
├── train_cnn.py            # Custom CNN training
├── train_transfer.py       # MobileNetV2 Transfer Learning
├── compare_results.py      # Aggregates metrics into CSV
├── dashboard.py            # Streamlit interactive dashboard
└── README.md               # Project documentation
```

## 4. Installation & Usage

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install numpy pandas scikit-learn tensorflow matplotlib seaborn opencv-python streamlit
```

### Step-by-Step Execution

1.  **Preprocessing**:
    ```bash
    python preprocess_datasets.py
    ```
2.  **Feature Extraction**:
    ```bash
    python feature_extraction.py
    ```
3.  **Train Models**:
    ```bash
    python train_svm.py
    python train_rf.py
    python train_cnn.py
    python train_transfer.py
    ```
4.  **Compare Results**:
    ```bash
    python compare_results.py
    ```
    This generates `results/results.csv`.

5.  **Launch Dashboard**:
    ```bash
    streamlit run dashboard.py
    ```

## 5. Results & Discussion

The project evaluates models based on Accuracy, Precision, Recall, F1-Score, Training Time, and Model Size.

-   **Deep Learning vs. Machine Learning**: DL models generally outperformed ML models on raw accuracy, especially for the complex Chest X-ray dataset.
-   **Transfer Learning**: MobileNetV2 achieved high accuracy with relatively quick convergence, demonstrating the power of pre-trained features.
-   **Efficiency**: SVM and Random Forest offered faster inference times but struggled with the high dimensionality and variability of image data compared to CNNs.

*Refer to `results/results.csv` and the Dashboard for detailed numerical results.*

## 6. Future Work

-   **Data Augmentation**: Implementing real-time augmentation to improve generalization.
-   **Hyperparameter Optimization**: Using Bayesian Optimization (e.g., Keras Tuner) for CNN architecture search.
-   **Explainability**: Integrating Grad-CAM to visualize regions of interest in X-ray images.

## 7. Contact & Citation

**Author**: [Your Name]
**Project Link**: [GitHub Repository Link]

*If you use this project for research, please cite:*
> [Your Name]. "Comparative Analysis of ML and DL Models for Image Classification." [Year].
