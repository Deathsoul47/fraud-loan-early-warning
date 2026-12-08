<div align="center">

# 🛡️ Fraud & Loan Default Early-Warning Engine

**Spot risky loans and suspicious transactions early, and understand *why* in plain English.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-Agentic%20AI-4285F4?logo=googlegemini&logoColor=white)
![Level](https://img.shields.io/badge/Level-Beginner%20friendly-2e7d32)

</div>

---

A beginner-friendly machine-learning app that rates a loan request or payment as **Safe (Low Risk)**, **Needs Review (Medium Risk)**, or **High Risk**. It generates its own realistic sample data, trains two models (a Random Forest baseline and a small Neural Network), compares them fairly on imbalanced data, explains every score in plain English, and includes an optional **Gemini Agentic AI Risk Investigator**.

> ⚠️ **Demo project.** It runs on synthetic data and is not meant for real lending decisions.

## 📑 Table of Contents

- [Features](#-features)
- [Quick Start](#-quick-start)
- [How It Works](#-how-it-works)
- [Project Structure](#-project-structure)
- [Using the App](#-using-the-app)
- [Optional: Agentic AI Risk Investigator](#-optional-agentic-ai-risk-investigator)
- [Model Comparison](#-model-comparison)
- [PyCharm Setup (Step by Step)](#-pycharm-setup-step-by-step)
- [Troubleshooting](#-troubleshooting)

## ✨ Features

| | |
|---|---|
| 🧪 **Zero data hunting** | `3,000` realistic synthetic loan & transaction records are generated automatically on first run. |
| ⚖️ **Fair to rare cases** | Imbalanced data (~18.7% risky) is handled using `class_weight="balanced"` (Random Forest) and training-only oversampling (Neural Network). |
| 🧠 **Baseline + Neural Network** | Compares a Random Forest baseline against a `scikit-learn` `MLPClassifier` Neural Network on an untouched test split. |
| 💾 **Auto-saved models** | Trained models and comparison metrics are saved under `models/` with `joblib`. |
| 🖱️ **One-click presets** | *Normal Borrower*, *Borderline Case*, and *High-Risk Alert*. |
| 🗣️ **Plain-English reasons** | Clear bullet points explaining *why* a case looks safe or risky. |
| 🤖 **Agentic AI Investigator** | Optional `gemini-3.8-flash` assistant (`agent.py`) that runs live what-if simulations and checks similar historical cases. |

## 🚀 Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Generate data, train both models, and print comparison
python train_models.py

# 4. Launch the app (opens http://localhost:8501)
streamlit run app.py
```

*(If you skip step 3, `app.py` automatically generates the sample data and trains both models on its first launch.)*

## 🧠 How It Works

```mermaid
flowchart LR
    A[data_generator.py<br/>3,000 synthetic cases] --> B[Stratified split<br/>75% train / 25% test]
    B --> C[Random Forest<br/>class_weight='balanced']
    B --> D[Balance train split +<br/>StandardScaler + MLP Neural Net]
    C --> E{Compare on unseen test set}
    D --> E
    E --> F[(models/<br/>baseline + neural_net)]
    F --> G[app.py + explainer.py<br/>Streamlit UI & Plain-English Reasons]
    G <--> H[agent.py<br/>Optional Gemini AI Tools]
```

**Inputs the models learn from**

| Feature | Meaning |
|---|---|
| `monthly_income` | Borrower's monthly income (`$1,500 – $18,000`) |
| `loan_amount` | Requested loan amount (`$500 – $60,000`) |
| `credit_score` | Credit score (`300 – 850`) |
| `missed_payments` | Past missed payments in the last 2 years (`0 – 10`) |
| `transaction_amount` | Recent payment/transaction size (`$15 – $15,000`) |
| `transaction_hour` | Hour of day (`0 – 23`, e.g., `2 AM` vs `2 PM`) |
| `unusual_location` | Unusual location or brand-new device (`0 = No`, `1 = Yes`) |
| `account_age_months` | How long the person has been a customer (`1 – 180` months) |

## 📁 Project Structure

```text
fraud-loan-early-warning/
├── data_generator.py           # Generates and loads sample_financial_data.csv
├── train_models.py             # Trains Random Forest + Neural Net, compares & saves metrics
├── explainer.py                # Translates scores into status badges and plain-English reasons
├── agent.py                    # Optional Gemini Agentic AI Risk Investigator with local tools
├── app.py                      # Streamlit web interface (Risk Checker + Model Performance tabs)
├── requirements.txt            # Python dependencies
├── data/                       # Auto-created on first run (sample_financial_data.csv)
└── models/                     # Auto-created on first run (.joblib models + comparison JSON)
```

## 🖥️ Using the App

1. **Try the Quick Examples** at the top of the screen (**Normal Borrower**, **Borderline Case**, or **High-Risk Alert**).
2. **Adjust the Sliders** for monthly income, loan amount, credit score, past missed payments, transaction size, time of day, device/location, and account age.
3. **Read the Result**:
   - **Risk Score (`0% – 100%`)**
   - **Status Badge**, color-coded:

     | Risk Score | Badge |
     |---|---|
     | `0% – 34%` | 🟢 **Safe (Low Risk)** |
     | `35% – 64%` | 🟡 **Needs Review (Medium Risk)** |
     | `65% – 100%` | 🔴 **High Risk** |

   - **Why This Score Looks Like This** with plain-English reasons and next-step guidance.
4. Open the **How the Models Perform & Sample Data** tab to see test metrics, top risk factors, and a preview of the built-in sample dataset.

## 🤖 Optional: Agentic AI Risk Investigator

The Risk Checker works completely offline out of the box. If you also want to ask follow-up questions (such as testing what-if loan amounts, checking similar past cases, or drafting customer messages):

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Either:
   - **Paste the key** into the **Gemini API Key** box in the app's left sidebar (kept only in memory for your session, never saved to disk), **or**
   - Set it as an environment variable before launching the app:
     ```powershell
     $env:GEMINI_API_KEY="your-api-key-here"
     .\.venv\Scripts\streamlit run app.py
     ```
3. Use the quick buttons or question box under **AI Risk Investigator (Agentic Assistant)** at the bottom of the **Risk Checker** tab.

*(Never paste or commit your real API key directly inside `.py` files.)*

## 📊 Model Comparison

Example output from a training run (`3,000` total records, `750` unseen test cases with `140` truly risky cases):

| Model | Overall Accuracy | Risky Cases Caught | False Alarms |
|---|---:|---:|---:|
| Random Forest (Baseline) | `79.1%` | `67.1%` (`94 / 140`) | `18.2%` (`111 / 610`) |
| Neural Network (`MLPClassifier`) | `76.0%` | `72.1%` (`101 / 140`) | `23.1%` (`141 / 610`) |

## 🧰 PyCharm Setup (Step by Step)

### 1. Open the project folder
- Open **PyCharm** → **File → Open…** → select the `fraud-loan-early-warning` folder → click **OK**.

### 2. Set up the virtual environment
- **Via Settings:** *Settings (`Ctrl+Alt+S`) → Project → Python Interpreter → Add Interpreter → Add Local Interpreter → Virtualenv → New* (or *Select existing* and pick `.venv\Scripts\python.exe`).
- **Via Terminal:**
  ```bash
  python -m venv .venv
  ```

### 3. Install the packages
In PyCharm's **Terminal** tab (with `.venv` active):
```bash
pip install -r requirements.txt
```

### 4. Train (optional), then launch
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
| `streamlit` is not recognized | Make sure `.venv` is active, or run `.\.venv\Scripts\streamlit run app.py`. |
| Port `8501` already in use | Run `streamlit run app.py --server.port 8502`. |
| Gemini `400 API_KEY_INVALID` | Create a key at [Google AI Studio](https://aistudio.google.com/apikey) (`AIza...`) and paste the full key with no extra spaces. |
| Gemini `403 SERVICE_DISABLED` (`AQ.` key) | Enable `aiplatform.googleapis.com` in your Google Cloud project or switch to an AI Studio `AIza...` key. |

---

<div align="center">
Built as a learning project: simple, modular, and easy to extend. 🚀
</div>
