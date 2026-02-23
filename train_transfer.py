import os
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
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

def build_transfer_model(input_shape, num_classes):
    """Builds MobileNetV2 based transfer learning model."""
    # Base model
    base_model = MobileNetV2(input_shape=input_shape,
                             include_top=False,
                             weights='imagenet')
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Custom head
    inputs = Input(shape=input_shape)
    # MobileNetV2 expects inputs in [-1, 1], but our data is [0, 1].
    # So we rescale: (x * 2) - 1
    x = tf.keras.layers.Rescaling(scale=2., offset=-1.)(inputs)
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs)
    return model, base_model

def get_model_size(model_path):
    """Returns model size in MB."""
    size_bytes = os.path.getsize(model_path)
    return size_bytes / (1024 * 1024)

def train_and_evaluate(dataset_name):
    print(f"\n--- Processing {dataset_name} for Transfer Learning (MobileNetV2) ---")
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_data(dataset_name)
    except FileNotFoundError:
        print(f"Data for {dataset_name} not found. Skipping.")
        return

    input_shape = X_train.shape[1:]
    num_classes = len(np.unique(y_train))
    print(f"Input Shape: {input_shape}, Classes: {num_classes}")

    model, base_model = build_transfer_model(input_shape, num_classes)
    
    # ---------------------------------------------------------
    # Phase 1: Train top layers
    # ---------------------------------------------------------
    print("Phase 1: Training top layers...")
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    history1 = model.fit(X_train, y_train,
                         epochs=10,
                         batch_size=32,
                         validation_data=(X_val, y_val),
                         verbose=1)
    
    # ---------------------------------------------------------
    # Phase 2: Fine-tuning
    # ---------------------------------------------------------
    print("Phase 2: Fine-tuning...")
    base_model.trainable = True
    # Freeze all layers except the last 30
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        
    model.compile(optimizer=Adam(learning_rate=1e-5),  # Lower learning rate
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    models_dir = 'models'
    os.makedirs(models_dir, exist_ok=True)
    checkpoint_path = os.path.join(models_dir, f'transfer_{dataset_name}.keras')
    
    callbacks = [
        ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    ]
    
    history2 = model.fit(X_train, y_train,
                         epochs=10,
                         batch_size=32,
                         validation_data=(X_val, y_val),
                         callbacks=callbacks,
                         verbose=1)
    
    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------
    print("Evaluating on test set...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    model_size_mb = get_model_size(checkpoint_path)
    
    metrics = {
        "dataset": dataset_name,
        "model": "MobileNetV2",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "model_size_mb": model_size_mb
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Model Size: {model_size_mb:.2f} MB")
    
    # Save Metrics
    results_dir = 'results'
    plots_dir = os.path.join(results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    with open(os.path.join(results_dir, f'transfer_metrics_{dataset_name}.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Plot Training History (Combine both phases)
    acc = history1.history['accuracy'] + history2.history['accuracy']
    val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
    loss = history1.history['loss'] + history2.history['loss']
    val_loss = history1.history['val_loss'] + history2.history['val_loss']
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Train')
    plt.plot(val_acc, label='Val')
    plt.axvline(x=9.5, color='green', linestyle='--', label='Fine-tuning Start')
    plt.title(f'Transfer Efficiency (Acc) - {dataset_name}')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Train')
    plt.plot(val_loss, label='Val')
    plt.axvline(x=9.5, color='green', linestyle='--', label='Fine-tuning Start')
    plt.title(f'Transfer Loss - {dataset_name}')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, f'transfer_history_{dataset_name}.png'))
    plt.close()
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
    plt.title(f'Transfer CM - {dataset_name}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join(plots_dir, f'transfer_confusion_matrix_{dataset_name}.png'))
    plt.close()
    
    # ROC Curve
    if num_classes == 2:
        fpr, tpr, _ = roc_curve(y_test, y_pred_probs[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, color='purple', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.title(f'Transfer ROC - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'transfer_roc_curve_{dataset_name}.png'))
        plt.close()
    else:
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        plt.figure()
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_pred_probs.ravel())
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color='purple', label=f'Micro-average ROC (area = {roc_auc:.2f})', linestyle=':', linewidth=4)
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.title(f'Transfer Multiclass ROC - {dataset_name}')
        plt.legend(loc="lower right")
        plt.savefig(os.path.join(plots_dir, f'transfer_roc_curve_{dataset_name}.png'))
        plt.close()

def main():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
            
    train_and_evaluate('cifar10')
    train_and_evaluate('chest_xray')

if __name__ == "__main__":
    main()
