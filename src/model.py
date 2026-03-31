import pickle
from sklearn.linear_model import LogisticRegression, SGDClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, recall_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def train_evaluate_save(model_name, model, X_train, X_test, y_train, y_test):
    """Trains any sklearn-compatible model, records curves, tests performance, and saves custom artifacts."""
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)
    
    # Safe naming for files
    file_prefix = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    
    print(f"\n--- Training {model_name} ---")
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    
    # Handle probas (SGDClassifier uses decision_function if probability=False, but we can just use calibration or decision_function proxy if needed.
    # Actually, SGDClassifier with loss='log_loss' inherently supports predict_proba.
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X_test)[:, 1]
    else:
        # Fallback for models without predict_proba
        d = model.decision_function(X_test)
        probas = np.exp(d) / (1 + np.exp(d))
        
    # Calculate metrics
    acc = accuracy_score(y_test, predictions)
    rec_malignant = recall_score(y_test, predictions, pos_label=1)
    
    print(f"{model_name} Accuracy: {acc:.4f}")
    print(f"{model_name} Recall (Malignant): {rec_malignant:.4f}")
    
    # 1. Save Training Curves (Accuracy vs Training Size)
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train, cv=5, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', color="tab:blue", label="Training Accuracy")
    plt.plot(train_sizes, test_mean, 'o-', color="tab:orange", label="Cross-Validation Accuracy")
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="tab:blue")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="tab:orange")
    plt.title(f"Learning Curves ({model_name})")
    plt.xlabel("Training Examples")
    plt.ylabel("Accuracy")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f'reports/figures/{file_prefix}_learning_curve.png')
    plt.close()
    
    # 2. Save Confusion Matrix
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign (0)', 'Malignant (1)'], yticklabels=['Benign', 'Malignant'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix ({model_name})')
    plt.tight_layout()
    plt.savefig(f'reports/figures/{file_prefix}_confusion_matrix.png')
    plt.close()
    
    # 3. Save ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, probas)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({model_name})')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f'reports/figures/{file_prefix}_roc_curve.png')
    plt.close()

    # 4. Save Model Architecture Text
    with open(f'reports/{file_prefix}_summary.txt', 'w') as f:
        f.write(f"=== {model_name} Summary ===\n")
        f.write("Objective: Binary Classification (Cancer Cells)\n")
        f.write("Class 1: Malignant, Class 0: Benign\n\n")
        f.write(f"Parameters:\n")
        for k, v in model.get_params().items():
            f.write(f" - {k}: {v}\n")
        f.write(f"\nFinal Test Accuracy: {acc:.4f}\n")
        f.write(f"Final Test Malignant Recall: {rec_malignant:.4f}\n")
        f.write(f"AUC Score: {roc_auc:.4f}\n")
    
    # 5. Save Pickled Model
    with open(f'models/{file_prefix}_model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    return {
        "acc": acc,
        "recall": rec_malignant,
        "file_prefix": file_prefix
    }



