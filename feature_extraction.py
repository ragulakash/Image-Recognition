import os
import numpy as np
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import cv2

def load_data(dataset_name):
    """Loads the preprocessed DL format data (images)."""
    base_path = 'data/processed/dl'
    X_train = np.load(os.path.join(base_path, f'{dataset_name}_train_X.npy'))
    X_val = np.load(os.path.join(base_path, f'{dataset_name}_val_X.npy'))
    X_test = np.load(os.path.join(base_path, f'{dataset_name}_test_X.npy'))
    y_train = np.load(os.path.join(base_path, f'{dataset_name}_train_y.npy'))
    y_val = np.load(os.path.join(base_path, f'{dataset_name}_val_y.npy'))
    y_test = np.load(os.path.join(base_path, f'{dataset_name}_test_y.npy'))
    return X_train, X_val, X_test, y_train, y_val, y_test

def extract_hog_features(images, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    """Extracts HOG features from a batch of images."""
    features = []
    print(f"Extracting HOG features for {len(images)} images...")
    for i, img in enumerate(images):
        # Convert to grayscale if RGB
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = img.squeeze()
        
        # Ensure image is in 0-255 range and uint8 for HOG (skimage handles floats too, but good to be explicit/consistent)
        # Actually skimage hog works fine with floats 0-1.
        
        fd = hog(img, orientations=orientations, pixels_per_cell=pixels_per_cell,
                 cells_per_block=cells_per_block, visualize=False, channel_axis=None)
        features.append(fd)
        
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1} images")
            
    return np.array(features)

def apply_pca(X_train, X_val, X_test, variance=0.95):
    """Applies PCA to retain specified variance."""
    print(f"Applying PCA to retain {variance*100}% variance...")
    
    # Standardize features before PCA
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    pca = PCA(n_components=variance)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    
    print(f"Original feature shape: {X_train.shape[1]}")
    print(f"Reduced feature shape: {X_train_pca.shape[1]}")
    print(f"Explained variance ratio: {np.sum(pca.explained_variance_ratio_):.4f}")
    
    return X_train_pca, X_val_pca, X_test_pca, pca

def save_features(X_train, X_val, X_test, y_train, y_val, y_test, dataset_name):
    """Saves the extracted features and labels."""
    output_dir = 'data/features/hog_pca'
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, f'{dataset_name}_train_X.npy'), X_train)
    np.save(os.path.join(output_dir, f'{dataset_name}_val_X.npy'), X_val)
    np.save(os.path.join(output_dir, f'{dataset_name}_test_X.npy'), X_test)
    np.save(os.path.join(output_dir, f'{dataset_name}_train_y.npy'), y_train)
    np.save(os.path.join(output_dir, f'{dataset_name}_val_y.npy'), y_val)
    np.save(os.path.join(output_dir, f'{dataset_name}_test_y.npy'), y_test)
    print(f"Saved HOG-PCA features for {dataset_name} to {output_dir}")

def process_dataset(dataset_name):
    print(f"\n--- Processing {dataset_name} ---")
    try:
        X_train, X_val, X_test, y_train, y_val, y_test = load_data(dataset_name)
    except FileNotFoundError:
        print(f"Data for {dataset_name} not found. Skipping.")
        return

    # HOG Extraction
    print("Extracting Training HOG features...")
    X_train_hog = extract_hog_features(X_train)
    print("Extracting Validation HOG features...")
    X_val_hog = extract_hog_features(X_val)
    print("Extracting Test HOG features...")
    X_test_hog = extract_hog_features(X_test)
    
    # PCA
    X_train_pca, X_val_pca, X_test_pca, _ = apply_pca(X_train_hog, X_val_hog, X_test_hog)
    
    # Save
    save_features(X_train_pca, X_val_pca, X_test_pca, y_train, y_val, y_test, dataset_name)

def main():
    process_dataset('cifar10')
    process_dataset('chest_xray')

if __name__ == "__main__":
    main()
