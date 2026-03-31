import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import os
import pickle

def clean_and_split_data(df, target_col='target', k_features=13):
    """Cleans data, selects top K features, and splits into train/test sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Train/Test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Select K Best Features (13 as requested for dashboard simplicity)
    selector = SelectKBest(score_func=f_classif, k=k_features)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel = selector.transform(X_test)
    
    selected_features = X.columns[selector.get_support()]
    
    # Standardize selected features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)
    X_test_scaled = scaler.transform(X_test_sel)
    
    os.makedirs('models', exist_ok=True)
    
    # Save the selector so the app knows which columns were selected
    with open('models/selector.pkl', 'wb') as f:
        pickle.dump(selector, f)
        
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, selected_features
