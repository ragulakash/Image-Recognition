import os
import numpy as np
import time
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

def load_features(dataset_name):
    """Loads HOG-PCA features and labels."""
    base_path = 'data/features/hog_pca'
    X_train = np.load(os.path.join(base_path, f'{dataset_name}_train_X.npy'))
    X_val = np.load(os.path.join(base_path, f'{dataset_name}_val_X.npy'))
    X_test = np.load(os.path.join(base_path, f'{dataset_name}_test_X.npy'))
    y_train = np.load(os.path.join(base_path, f'{dataset_name}_train_y.npy'))
    y_val = np.load(os.path.join(base_path, f'{dataset_name}_val_y.npy'))
    y_test = np.load(os.path.join(base_path, f'{dataset_name}_test_y.npy'))
    
    return X_train, X_test, y_train, y_test

def train_rf(X_train, y_train):
    """Trains Random Forest using GridSearchCV."""
    print("Starting Random Forest training with GridSearchCV...")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    # Using a smaller subset for grid search if dataset is huge
    if len(X_train) > 5000:
        print(f"Subsampling training data for GridSearch from {len(X_train)} to 5000...")
        indices = np.random.choice(len(X_train), 5000, replace=False)
        X_train_small = X_train[indices]
        y_train_small = y_train[indices]
    else:
        X_train_small = X_train
        y_train_small = y_train

    rf = RandomForestClassifier(random_state=42)
    clf = GridSearchCV(rf, param_grid, cv=3, verbose=1, n_jobs=-1)
    
    start_time = time.time()
    clf.fit(X_train_small, y_train_small)
    train_time = time.time() - start_time
    
    print(f"Best parameters: {clf.best_params_}")
    
    # Retrain on full training data with best params if subsampled
    best_model = clf.best_estimator_
    if len(X_train) > 5000:
        print("Retraining best model on full training set...")
        start_time = time.time()
        best_model.fit(X_train, y_train)
        train_time += (time.time() - start_time)
        
    return best_model, train_time

def evaluate_model(model, X_test, y_test, dataset_name, train_time):
    """Evaluates the model and saves metrics/plots."""
    print("Evaluating model...")
    results_dir = 'results'
    plots_dir = os.path.join(results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # Inference Code
    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    y_proba = model.predict_proba(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        "dataset": dataset_name,
        "best_params": model.get_params(),
        "train_time_sec": train_time,
        "inference_time_sec": inference_time,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    
    # Save Metrics
    metrics_path = os.path.join(results_dir, f'rf_metrics_{dataset_name}.json')
    with open(metrics_path, 'w') as f:
        safe_metrics = metrics.copy()
        # Convert params to string for JSON serialization
        safe_metrics['best_params'] = str(safe_metrics['best_params'])
        json.dump(safe_metrics, f, indent=4)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens') # Different color for RF
    plt.title(f'RF Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join(plots_dir, f'rf_confusion_matrix_{dataset_name}.png'))
    plt.close()
    
    # ROC Curve
    n_classes = len(np.unique(y_test))
    if n_classes == 2:
        # Binary case
        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, color='green', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'RF ROC Curve - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'rf_roc_curve_{dataset_name}.png'))
        plt.close()
    else:
        # Multiclass case (Micro-average)
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        plt.figure()
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_proba.ravel())
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='green', label=f'Micro-average ROC (area = {roc_auc:.2f})', linestyle=':', linewidth=4)
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'RF Multiclass ROC Curve - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'rf_roc_curve_{dataset_name}.png'))
        plt.close()

def process_dataset(dataset_name):
    print(f"\n--- Processing {dataset_name} for Random Forest ---")
    try:
        X_train, X_test, y_train, y_test = load_features(dataset_name)
    except FileNotFoundError:
        print(f"Features for {dataset_name} not found. Skipping.")
        return

    model, train_time = train_rf(X_train, y_train)
    evaluate_model(model, X_test, y_test, dataset_name, train_time)

def main():
    process_dataset('cifar10')
    process_dataset('chest_xray')

if __name__ == "__main__":
    main()
