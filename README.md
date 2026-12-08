README
 · MD


<div align="center">
 
# 🛡️ Fraud & Loan Default Early-Warning Engine
 
**Spot risky loans early, and understand *why* in plain English.**
 
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Level](https://img.shields.io/badge/Level-Beginner%20friendly-2e7d32)
 
</div>
 
---
 
A beginner-friendly machine-learning app that rates a borrower as **Safe**, **Needs Review** or **High Risk**. It generates its own realistic sample data, trains two models (a Random Forest baseline and a small neural network), compares them fairly, and serves the winner through a clean Streamlit screen made for non-technical users.
 
> ⚠️ **Demo project.** It runs on synthetic data and is not meant for real lending decisions.
 
## 📑 Table of Contents
 
- [Features](#-features)
- [Quick Start](#-quick-start)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Using the App](#-using-the-app)
- [Model Comparison](#-model-comparison)
- [PyCharm Setup (Step by Step)](#-pycharm-setup-step-by-step)
- [Troubleshooting](#-troubleshooting)
- [Ideas for Next Steps](#-ideas-for-next-steps)
 
## ✨ Features
 
| | |
|---|---|
| 🧪 **Zero data hunting** | 1,500 realistic synthetic borrowers are generated automatically. |
| ⚖️ **Fair to rare cases** | Imbalanced data is handled with class weights (Random Forest) and oversampling (neural network). |
| 🤖 **Two models, one winner** | Random Forest vs. neural network, compared on Precision, Recall, F1 and ROC-AUC. |
| 💾 **Reusable artifacts** | The best model and the scaler are saved to disk with `joblib`. |
| 🖱️ **One-click presets** | *Low-Risk Borrower*, *Borderline Case* and *High-Risk Alert*. |
| 🗣️ **Plain-English reasons** | Up to three clear reasons, such as *"Loan amount is 110% of yearly income"*. |
 
## 🚀 Quick Start
 
```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
 
# 2. Install dependencies
pip install -r requirements.txt
 
# 3. Generate data, train both models, save the best one
python train_models.py
 
# 4. Launch the app (opens http://localhost:8501)
streamlit run app.py
```
 
## 🧠 How It Works
 
```mermaid
flowchart LR
    A[data_manager.py<br/>Generate synthetic data] --> B[Split 80/20<br/>train / test]
    B --> C[Scale features<br/>StandardScaler]
    C --> D[Random Forest<br/>class weights]
    C --> E[Neural Network<br/>oversampled data]
    D --> F{Compare on test set<br/>Precision · Recall · F1 · ROC-AUC}
    E --> F
    F --> G[(models/<br/>best_model + scaler)]
    G --> H[app.py<br/>Streamlit UI]
```
 
**Inputs the models learn from**
 
| Feature | Meaning |
|---|---|
| `monthly_income` | Borrower's monthly income |
| `loan_amount` | Amount requested |
| `credit_score` | 300 – 850 |
| `past_missed_payments` | Number of missed payments (0 – 12) |
| `transaction_anomaly_score` | 0 = normal activity, 100 = very unusual |
| `loan_to_income_ratio` | Loan ÷ yearly income (calculated automatically) |
 
## 📁 Project Structure
 
```text
fraud_loan_engine/
├── data_manager.py     # Synthetic data, feature engineering, scaling, balancing
├── train_models.py     # Trains both models, compares them, saves the winner
├── app.py              # Streamlit interface
├── requirements.txt    # Python dependencies
├── synthetic_loans.csv # Created by training (open it to inspect the data)
└── models/             # Created by training
    ├── best_model.joblib
    ├── scaler.joblib
    └── model_info.json
```
 
## 🖥️ Using the App
 
1. **Click a preset** to load an example borrower instantly.
2. **Adjust the sliders**: income, loan amount, credit score, missed payments and anomaly score.
3. **Read the result**:
   - **Risk percentage** from 0 % to 100 %.
   - **Status badge**, colour-coded:
 
     | Risk | Badge |
     |---|---|
     | 0 % – 29 % | 🟢 **Safe** |
     | 30 % – 59 % | 🟠 **Needs Review** |
     | 60 % – 100 % | 🔴 **High Risk** |
 
   - **"Why this score?"** with up to three plain-English reasons.
 
Example presets and the scores they typically produce:
 
| Preset | Typical outcome |
|---|---|
| Low-Risk Borrower | ≈ 18 % → Safe |
| Borderline Case | ≈ 40 % → Needs Review |
| High-Risk Alert | ≈ 91 % → High Risk |
 
*Exact numbers can shift slightly if you change the data settings.*
 
## 📊 Model Comparison
 
Example output from one training run (test set, 300 unseen borrowers):
 
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest (baseline) | 0.436 | 0.641 | 0.519 | **0.796** |
| Neural Network (ANN) | 0.354 | 0.719 | 0.474 | 0.753 |
 
**Reading the metrics**
 
- **Precision**: of the people flagged risky, how many truly were?
- **Recall**: of all truly risky people, how many did we catch?
- **F1**: one number balancing precision and recall.
- **ROC-AUC**: how well the model ranks risky above safe (0.5 = coin flip, 1.0 = perfect).
 
The model with the highest **ROC-AUC** is saved for the app. On small tabular data like this, a simple baseline often matches or beats a neural network, which is a useful lesson in itself.
 
## 🧰 PyCharm Setup (Step by Step)
 
### 1. Create or open the project
- **New:** *File → New Project*, name it `fraud_loan_engine`, choose **Virtualenv**, pick Python 3.10+.
- **Existing folder:** *File → Open…* and select the project folder.
 
### 2. Set up the virtual environment
A virtual environment keeps this project's packages separate from everything else on your computer.
 
- **Via settings:** *Settings (Ctrl+Alt+S) → Project → Python Interpreter → Add Interpreter → Add Local Interpreter → Virtualenv → New*.
- **Via terminal:** `python -m venv .venv`, then activate it (see [Quick Start](#-quick-start)). You should see `(.venv)` at the start of the terminal line.
 
### 3. Install the packages
In the PyCharm **Terminal** tab:
 
```bash
pip install -r requirements.txt
```
 
### 4. Train, then launch
```bash
python train_models.py
streamlit run app.py
```
 
### 5. (Optional) Run the app with PyCharm's green ▶ button
1. Open the run-configuration dropdown → **Edit Configurations…**
2. Click **+** → **Python**, name it `Run Web App`.
3. Change *Script path* to **Module name** and enter `streamlit`.
4. Set **Parameters** to `run app.py`, then click **OK** and press ▶.
 
## 🛠️ Troubleshooting
 
| Problem | Fix |
|---|---|
| "No trained model found" | Run `python train_models.py` first, from the project's root folder. |
| `streamlit` is not recognised | The virtual environment isn't active. Look for `(.venv)` in the terminal. |
| Sliders don't react to a preset | Keep the slider `key=` names (`income`, `loan`, `credit`, `missed`, `anomaly`) identical to the preset dictionary keys. |
| Port 8501 already in use | Run `streamlit run app.py --server.port 8502`. |
 
## 🌱 Ideas for Next Steps
 
- [ ] Add **Logistic Regression** as a third model.
- [ ] Try bigger networks, e.g. `hidden_layer_sizes=(32, 16)`.
- [ ] Add a feature-importance chart to the app.
- [ ] Explain scores with **SHAP** instead of simple rules.
- [ ] Swap in a real public dataset, such as the Kaggle credit-card fraud data.
- [ ] Add a "Model Performance" tab that charts the comparison table.
 
---
 
<div align="center">
Built as a learning project: simple, modular and easy to extend. 🚀
</div>
