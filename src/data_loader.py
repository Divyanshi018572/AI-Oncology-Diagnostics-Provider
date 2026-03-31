import pandas as pd
import os
from sklearn.datasets import load_breast_cancer

def load_data(filepath='data/breast_cancer.csv'):
    """Loads dataset from filepath, or downloads and saves it if not present."""
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    
    # Otherwise load from sklearn and save
    print("Downloading Breast Cancer Dataset from sklearn...")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    
    # Sklearn encodes malignant as 0, benign as 1.
    # In medical ML, we generally want the disease to be the positive class (1).
    # We invert it here: Malignant = 1, Benign = 0.
    df['target'] = 1 - data.target
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    
    return df
