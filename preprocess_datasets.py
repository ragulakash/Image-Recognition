import os
import cv2
import numpy as np
import pickle
import tarfile
import zipfile
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from glob import glob

def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        response = requests.get(url, stream=True)
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=1024):
                if chunk:
                    f.write(chunk)
        print(f"Downloaded {filename}")

def extract_file(filename, extract_path='.'):
    print(f"Extracting {filename}...")
    if filename.endswith('.tar.gz'):
        with tarfile.open(filename, 'r:gz') as tar:
            tar.extractall(path=extract_path)
    elif filename.endswith('.zip'):
        with zipfile.open(filename, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    print(f"Extracted to {extract_path}")

def load_cifar10(path):
    def unpickle(file):
        with open(file, 'rb') as fo:
            dict = pickle.load(fo, encoding='bytes')
        return dict

    images = []
    labels = []
    for i in range(1, 6):
        batch = unpickle(os.path.join(path, f'data_batch_{i}'))
        images.append(batch[b'data'])
        labels.extend(batch[b'labels'])
    
    test_batch = unpickle(os.path.join(path, 'test_batch'))
    images.append(test_batch[b'data'])
    labels.extend(test_batch[b'labels'])
    
    images = np.vstack(images).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.array(labels)

def load_chest_xray(path):
    images = []
    labels = []
    # Search for NORMAL and PNEUMONIA in all subdirectories (train, val, test)
    categories = ['NORMAL', 'PNEUMONIA']
    for category in categories:
        files = glob(os.path.join(path, '**', category, '*.jpeg'), recursive=True)
        print(f"Loading {len(files)} images for {category}...")
        for f in files:
            img = cv2.imread(f)
            if img is not None:
                images.append(img)
                labels.append(category)
    return images, np.array(labels)

def preprocess_images(images, size=(128, 128)):
    processed = []
    for img in images:
        img = cv2.resize(img, size)
        img = img.astype('float32') / 255.0
        processed.append(img)
    return np.array(processed)

def save_datasets(X, y, name_prefix):
    # Split: 70-15-15
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
    
    # DL format (tensors)
    os.makedirs('data/processed/dl', exist_ok=True)
    np.save(f'data/processed/dl/{name_prefix}_train_X.npy', X_train)
    np.save(f'data/processed/dl/{name_prefix}_val_X.npy', X_val)
    np.save(f'data/processed/dl/{name_prefix}_test_X.npy', X_test)
    np.save(f'data/processed/dl/{name_prefix}_train_y.npy', y_train)
    np.save(f'data/processed/dl/{name_prefix}_val_y.npy', y_val)
    np.save(f'data/processed/dl/{name_prefix}_test_y.npy', y_test)
    
    # ML format (flattened)
    os.makedirs('data/processed/ml', exist_ok=True)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    np.save(f'data/processed/ml/{name_prefix}_train_X.npy', X_train_flat)
    np.save(f'data/processed/ml/{name_prefix}_val_X.npy', X_val_flat)
    np.save(f'data/processed/ml/{name_prefix}_test_X.npy', X_test_flat)
    np.save(f'data/processed/ml/{name_prefix}_train_y.npy', y_train)
    np.save(f'data/processed/ml/{name_prefix}_val_y.npy', y_val)
    np.save(f'data/processed/ml/{name_prefix}_test_y.npy', y_test)
    
    print(f"Saved processed {name_prefix} datasets.")

def main():
    # CIFAR-10
    cifar_url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    cifar_file = "cifar-10-python.tar.gz"
    if not os.path.exists('cifar-10-batches-py'):
        download_file(cifar_url, cifar_file)
        extract_file(cifar_file)
    
    print("Processing CIFAR-10...")
    X_cifar, y_cifar = load_cifar10('cifar-10-batches-py')
    X_cifar = preprocess_images(X_cifar)
    
    le_cifar = LabelEncoder()
    y_cifar_encoded = le_cifar.fit_transform(y_cifar)
    save_datasets(X_cifar, y_cifar_encoded, 'cifar10')
    
    # Chest X-ray
    # Note: Chest X-ray is large and usually requires Kaggle API. 
    # I'll assume the user might have it or provides a path.
    # For demonstration, I'll check if a 'chest_xray' folder exists.
    chest_path = 'chest_xray'
    if os.path.exists(chest_path):
        print("Processing Chest X-ray...")
        X_chest, y_chest = load_chest_xray(chest_path)
        X_chest = preprocess_images(X_chest)
        
        le_chest = LabelEncoder()
        y_chest_encoded = le_chest.fit_transform(y_chest)
        save_datasets(X_chest, y_chest_encoded, 'chest_xray')
    else:
        print("Chest X-ray dataset directory ('chest_xray') not found. Skipping.")

if __name__ == "__main__":
    main()
