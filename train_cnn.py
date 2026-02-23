import os
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

def load_data(dataset_name):
    """Loads preprocessed image tensors and labels."""
    base_path = 'data/processed/dl'
    X_train = np.load(os.path.join(base_path, f'{dataset_name}_train_X.npy'))
    X_val = np.load(os.path.join(base_path, f'{dataset_name}_val_X.npy'))
    X_test = np.load(os.path.join(base_path, f'{dataset_name}_test_X.npy'))
    y_train = np.load(os.path.join(base_path, f'{dataset_name}_train_y.npy'))
    y_val = np.load(os.path.join(base_path, f'{dataset_name}_val_y.npy'))
    y_test = np.load(os.path.join(base_path, f'{dataset_name}_test_y.npy'))
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_cnn(input_shape, num_classes):
    """Builds the custom CNN architecture."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        
        Dense(num_classes, activation='softmax') # Assuming categorical encoding or sparse integers
    ])
    return model

def train_and_evaluate(dataset_name):
    print(f"\n--- Processing {dataset_name} for CNN ---")
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_data(dataset_name)
    except FileNotFoundError:
        print(f"Data for {dataset_name} not found. Skipping.")
        return

    # Determine dimensions and classes
    input_shape = X_train.shape[1:]
    num_classes = len(np.unique(y_train))
    
    print(f"Input Shape: {input_shape}, Classes: {num_classes}")

    model = build_cnn(input_shape, num_classes)
    
    # Compilation
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy', # using sparse integers from LabelEncoder
                  metrics=['accuracy'])
    
    # Callbacks
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    checkpoint_path = os.path.join(models_dir, f'cnn_{dataset_name}.keras')
    
    callbacks = [
        ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
    
    # Training
    print("Starting training...")
    history = model.fit(X_train, y_train,
                        epochs=20,
                        batch_size=32,
                        validation_data=(X_val, y_val),
                        callbacks=callbacks,
                        verbose=1)
    
    # Evaluation
    print("Evaluating on test set...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        "dataset": dataset_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    
    # Save Metrics
    results_dir = 'results'
    plots_dir = os.path.join(results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    with open(os.path.join(results_dir, f'cnn_metrics_{dataset_name}.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Plot Training History
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.title(f'Model Accuracy - {dataset_name}')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train')
    plt.plot(history.history['val_loss'], label='Val')
    plt.title(f'Model Loss - {dataset_name}')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, f'cnn_history_{dataset_name}.png'))
    plt.close()
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges')
    plt.title(f'CNN Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join(plots_dir, f'cnn_confusion_matrix_{dataset_name}.png'))
    plt.close()
    
    # ROC Curve
    if num_classes == 2:
        fpr, tpr, _ = roc_curve(y_test, y_pred_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'CNN ROC Curve - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'cnn_roc_curve_{dataset_name}.png'))
        plt.close()
    else:
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        plt.figure()
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_pred_probs.ravel())
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='darkorange', label=f'Micro-average ROC (area = {roc_auc:.2f})', linestyle=':', linewidth=4)
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'CNN Multiclass ROC Curve - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'cnn_roc_curve_{dataset_name}.png'))
        plt.close()

def main():
    # Only limit GPU memory if GPUs are available to avoid OOM
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    # Process Datasets
    process_dataset('cifar10')
    process_dataset('chest_xray')

def process_dataset(name):
    train_and_evaluate(name)

if __name__ == "__main__":
    main()
