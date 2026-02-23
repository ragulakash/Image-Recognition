import os
import json
import pandas as pd
import glob
import numpy as np

def load_metrics():
    """Loads all metric JSON files from the results directory."""
    results_dir = 'results'
    pattern = os.path.join(results_dir, '*_metrics_*.json')
    files = glob.glob(pattern)
    
    all_metrics = []
    
    for file_path in files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            # Determine model type from filename if not valid in json
            filename = os.path.basename(file_path)
            if 'svm' in filename:
                model_type = 'SVM'
            elif 'rf' in filename:
                model_type = 'Random Forest'
            elif 'cnn' in filename:
                model_type = 'Custom CNN'
            elif 'transfer' in filename:
                model_type = 'Transfer Learning (MobileNetV2)'
            else:
                model_type = 'Unknown'
                
            # Normalize data
            entry = {
                'Model': model_type,
                'Dataset': data.get('dataset', 'Unknown'),
                'Accuracy': data.get('accuracy', 0),
                'Precision': data.get('precision', 0),
                'Recall': data.get('recall', 0),
                'F1-Score': data.get('f1_score', 0),
                'Train Time (s)': data.get('train_time_sec', np.nan),
                'Inference Time (s)': data.get('inference_time_sec', np.nan),
                'Model Size (MB)': data.get('model_size_mb', np.nan)
            }
            all_metrics.append(entry)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    return all_metrics

def main():
    import numpy as np # Needed for NaN
    
    metrics_list = load_metrics()
    
    if not metrics_list:
        print("No metrics found.")
        return

    df = pd.DataFrame(metrics_list)
    
    # Sort for better readability
    df = df.sort_values(by=['Dataset', 'Accuracy'], ascending=[True, False])
    
    # Reorder columns
    cols = ['Dataset', 'Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 
            'Train Time (s)', 'Inference Time (s)', 'Model Size (MB)']
    df = df[cols]
    
    print("\n--- Consolidated Results ---")
    print(df.to_string(index=False))
    
    output_path = os.path.join('results', 'results.csv')
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    main()
