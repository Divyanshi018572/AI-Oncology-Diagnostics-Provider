import os
import pickle
from src.data_loader import load_data
from src.preprocess import clean_and_split_data
from src.model import train_evaluate_save
from sklearn.linear_model import LogisticRegression, SGDClassifier
import xgboost as xgb

def run_pipeline():
    print("--- Starting Cancer Cell Classification Pipeline ---")
    
    # 1. Load Data
    print("Loading data...")
    df = load_data('data/breast_cancer.csv')
    print(f"Data shape: {df.shape}")
    
    # 2. Preprocess Data
    print("\nPreprocessing data (Scaling and Stratified Split)...")
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = clean_and_split_data(df, target_col='target')
    print(f"Train set: {X_train_scaled.shape[0]} samples")
    print(f"Test set: {X_test_scaled.shape[0]} samples")
    
    # Save the scaler for inference in app
    os.makedirs('models', exist_ok=True)
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    # Save feature names for inference UI
    with open('models/feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names.tolist(), f)
    print("Scaler and feature names saved to models/")

    # 3. Define Top 3 Models
    models = {
        "SGD (Logistic)": SGDClassifier(loss='log_loss', class_weight='balanced', max_iter=1000, random_state=42),
        "Logistic Regression": LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
        "XGBoost Classifier": xgb.XGBClassifier(max_depth=3, learning_rate=0.05, n_estimators=150, scale_pos_weight=3.5, eval_metric='logloss', random_state=42, use_label_encoder=False)
    }
    
    # 4. Train, Evaluate, Create Curves, Save Objects Loop
    model_metadata = {}
    for name, model in models.items():
        res = train_evaluate_save(name, model, X_train_scaled, X_test_scaled, y_train, y_test)
        model_metadata[name] = res
        
    with open('models/metadata.pkl', 'wb') as f:
        pickle.dump(model_metadata, f)
        
    print("\n--- All 3 Models Pipeline Completed Successfully ---")

if __name__ == "__main__":
    run_pipeline()
