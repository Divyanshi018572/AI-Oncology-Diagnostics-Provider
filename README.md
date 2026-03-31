# 🔬 Cancer Cell Classification Engine

**Short Description:**
AI-powered identification of **Malignant** or **Benign** breast cell nuclei with a focus on high diagnostic recall.

---

## 📖 Project Overview
This project addresses the critical need for automated diagnostic assistance in oncology. Using the **Breast Cancer Wisconsin (Diagnostic) Dataset**, we've built a modular pipeline that:
1. **Curates Data**: Fetches and cleans medical data with stratified sampling.
2. **Selects Features**: Identifies the 13 most statistically relevant features (out of 30) using ANOVA-based `SelectKBest`.
3. **Trains Multi-Model AI**: Evaluates three distinct philosophies (SGD for High Recall, Logistic Regression for Accuracy, and XGBoost for robust performance).
4. **Visualizes Performance**: Generates in-depth medical metrics including ROC curves, Confusion Matrices, and Learning Curves.
5. **Deploys Dashboard**: A premium Streamlit interface allows users to input patient cellular data and receive an AI-driven diagnosis with a confidence probability.

---

## 🛠️ How to Use

### 1. 📥 Clone & Install
```bash
git clone <your-repository-url>
cd 11_Cancer_Cell_Classification
pip install -r requirements.txt
```

### 2. 🚂 Train the Models
To generate the latest model weights (`.pkl`) and visualization reports (`.png`), run the pipeline:
```bash
python train.py
```

### 3. 🚀 Launch the Dashboard
Start the interactive Streamlit engine:
```bash
streamlit run app.py
```

### 4. 🏥 Making a Diagnosis
1. Open the UI in your browser.
2. **Select Model**: Use the sidebar to choose between *High Recall* (cautious) or *Balanced Accuracy*.
3. **Input Data**: Adjust the 13 feature sliders based on the cell image analysis (e.g., Mean Radius, Perimiter).
4. **Predict**: Click the "Predict Classification" button to see the AI's diagnosis and confidence level.

---

## 📂 Project Structure (Cookiecutter Data Science)
- `data/`: Raw dataset.
- `models/`: Trained model binaries.
- `reports/`: Text summaries and diagnostic plots.
- `src/`: Modular Python logic for loading, preprocessing, and model training.
- `app.py`: Streamlit frontend.
- `train.py`: Main entry point for training.

---

## 🛡️ Medical Disclaimer
*This tool is intended for research and educational purposes. Always consult a healthcare professional for actual medical diagnosis.*

---

## 📄 License
This project is licensed under the **MIT License**. See the `LICENSE` file for details.
