# Fraud & Loan Default Early-Warning Engine

A beginner-friendly Python app that checks whether a loan application or payment looks **Safe**, **Needs Review**, or is **High Risk**—and explains *why* in plain, everyday language.

No external datasets or complicated setup are needed. The project generates realistic sample financial records on its first run, trains two machine learning models, and opens a simple interactive web screen.

---

## What Is Inside This Project?

| File | What It Does |
| :--- | :--- |
| `data_generator.py` | Creates a built-in sample dataset (`data/sample_financial_data.csv`) of normal and risky loans/transactions. |
| `train_models.py` | Trains a **Random Forest** baseline model and a small **Artificial Neural Network** (`MLPClassifier`), handles imbalanced data fairly, and prints a plain-English comparison. |
| `explainer.py` | Turns raw numbers and risk scores (0–100%) into everyday status badges and clear bullet-point reasons. |
| `app.py` | Runs the interactive Streamlit web interface with sliders, one-click example presets, and model performance charts. |
| `requirements.txt` | Lists the Python packages needed to run the project. |

---

## Step-by-Step Setup in PyCharm

### 1. Open the Project Folder in PyCharm
1. Open **PyCharm**.
2. Click **Open** (or **File -> Open...** in the top menu).
3. Browse to and select the `fraud-loan-early-warning` folder, then click **OK**.

### 2. Set Up a Python Virtual Environment
A virtual environment keeps this project's packages separate from the rest of your computer.

**Option A: Using PyCharm's Settings Menu**
1. Open **Settings** (Windows/Linux: `Ctrl + Alt + S`) or **Preferences** (Mac: `Cmd + ,`).
2. Go to **Project: fraud-loan-early-warning -> Python Interpreter**.
3. Click **Add Interpreter -> Add Local Interpreter...**
4. Choose **Virtualenv Environment -> New**, make sure the location ends with `.venv`, and click **OK**.

*(Tip: If `.venv` already exists in the folder, choose **Select existing** and pick `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on Mac/Linux.)*

**Option B: Using PyCharm's Terminal**
1. Click the **Terminal** tab at the bottom of PyCharm.
2. Run:
   ```bash
   python -m venv .venv
   ```
3. Activate it:
   - **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
   - **Windows (Command Prompt):** `.venv\Scripts\activate.bat`
   - **Mac / Linux:** `source .venv/bin/activate`

### 3. Install the Required Packages
In PyCharm's **Terminal** (with your virtual environment active), run:

```bash
pip install -r requirements.txt
```

*(PyCharm may also show a small banner at the top of a `.py` file offering **"Install requirement"**—you can click that too!)*

---

## How to Run the Project

### Step 1 (Optional): Train & Compare Models in the Terminal
If you want to see the plain-English accuracy and risk-catching comparison right inside PyCharm:
- Right-click `train_models.py` and select **Run 'train_models'**, **or**
- Run in the Terminal:
  ```bash
  python train_models.py
  ```

*(If you skip this step, the web app will automatically generate the sample data and train the models on its very first launch!)*

### Step 2: Launch the Interactive Web App
In PyCharm's **Terminal** (with `.venv` active), run:

```bash
streamlit run app.py
```

Your default web browser will open automatically at `http://localhost:8501`.

**Want to launch the web app using PyCharm's green Play button?**
1. Click the Run Configuration dropdown at the top-right of PyCharm -> **Edit Configurations...**
2. Click **+** -> **Python**.
3. Name it `Run Web App`.
4. Change **Script path** to **Module name** and type: `streamlit`
5. In **Parameters**, type: `run app.py`
6. Click **OK** and press the green **Run** button!

---

## How to Use the App
1. **Try the Quick Examples** at the top of the screen (**Normal Borrower**, **Borderline Case**, or **High-Risk Alert**) to see how the score changes right away.
2. **Adjust the Sliders** for monthly income, loan amount, credit score, past missed payments, transaction size, time of day, and location/device.
3. **Read the Result**:
   - **Risk Score (0% – 100%)**
   - **Status Badge**:
     - **Safe (Low Risk)**: 0% – 34%
     - **Needs Review (Medium Risk)**: 35% – 64%
     - **High Risk**: 65% – 100%
   - **Why This Score Looks Like This**: Plain-English reasons explaining what pushed the score up or kept it low.
4. Click the **How the Models Perform & Sample Data** tab to see how well the Random Forest baseline and Neural Network performed on unseen test cases.
