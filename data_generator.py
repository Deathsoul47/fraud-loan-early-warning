"""Sample dataset generator for the Fraud & Loan Default Early-Warning Engine.

Creates a realistic, slightly imbalanced dataset of loans and transactions so the
project runs immediately out of the box without needing external CSV downloads.
"""

from pathlib import Path
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "monthly_income",
    "loan_amount",
    "credit_score",
    "missed_payments",
    "transaction_amount",
    "transaction_hour",
    "unusual_location",
    "account_age_months",
]

TARGET_COLUMN = "is_risky"

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_financial_data.csv"


def generate_sample_dataset(
    n_samples: int = 3000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic dataset of normal and risky loan/transaction cases.

    Roughly 12% to 15% of rows represent risky cases (loan default or fraud),
    mirroring real-world financial data where risky events are a smaller minority.
    """
    rng = np.random.default_rng(random_state)

    # Monthly income ($1,500 to $18,000, skewed like real salaries)
    monthly_income = np.clip(
        rng.lognormal(mean=8.45, sigma=0.45, size=n_samples),
        1500,
        18000,
    )
    monthly_income = np.round(monthly_income / 50.0) * 50.0

    # Requested loan amount ($500 to $60,000)
    income_multiplier = rng.lognormal(mean=0.95, sigma=0.75, size=n_samples)
    loan_amount = np.clip(monthly_income * income_multiplier, 500, 60000)
    loan_amount = np.round(loan_amount / 100.0) * 100.0

    # Credit score (300 to 850)
    credit_score = np.clip(
        rng.normal(loc=685, scale=85, size=n_samples),
        300,
        850,
    ).astype(int)

    # Past missed payments in the last 2 years (mostly 0, occasionally higher)
    missed_payments = np.clip(
        rng.negative_binomial(n=0.45, p=0.45, size=n_samples),
        0,
        10,
    ).astype(int)

    # Recent transaction amount ($15 to $15,000)
    tx_base = rng.lognormal(mean=5.1, sigma=1.15, size=n_samples)
    transaction_amount = np.clip(np.round(tx_base, 0), 15, 15000)

    # Transaction hour (0-23): mostly daytime/evening, ~16% late night (0-5 AM)
    is_late_night_draw = rng.random(n_samples) < 0.16
    daytime_hours = rng.integers(6, 24, size=n_samples)
    night_hours = rng.integers(0, 6, size=n_samples)
    transaction_hour = np.where(is_late_night_draw, night_hours, daytime_hours).astype(int)

    # Unusual location or brand-new device (0 = No, 1 = Yes)
    unusual_location = (rng.random(n_samples) < 0.13).astype(int)

    # Customer account age in months (1 to 180)
    account_age_months = np.clip(
        rng.gamma(shape=2.0, scale=22.0, size=n_samples).astype(int),
        1,
        180,
    )

    # Combine realistic risk drivers into a risk score (log-odds)
    loan_to_income = loan_amount / np.maximum(monthly_income, 1.0)
    tx_to_income = transaction_amount / np.maximum(monthly_income, 1.0)
    is_late_night = ((transaction_hour >= 0) & (transaction_hour <= 5)).astype(float)
    is_new_account = (account_age_months < 6).astype(float)

    risk_logit = (
        -3.55
        + 0.42 * np.maximum(loan_to_income - 3.0, 0.0)
        + 1.35 * np.maximum(tx_to_income - 0.35, 0.0)
        + 0.016 * np.maximum(650 - credit_score, 0)
        - 0.006 * np.maximum(credit_score - 700, 0)
        + 0.85 * missed_payments
        + 1.15 * is_late_night
        + 1.55 * unusual_location
        + 1.25 * (is_late_night * unusual_location)
        + 0.95 * is_new_account
        + rng.normal(0.0, 0.55, size=n_samples)
    )

    risk_probability = 1.0 / (1.0 + np.exp(-risk_logit))
    is_risky = (rng.random(n_samples) < risk_probability).astype(int)

    df = pd.DataFrame(
        {
            "monthly_income": monthly_income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "missed_payments": missed_payments,
            "transaction_amount": transaction_amount,
            "transaction_hour": transaction_hour,
            "unusual_location": unusual_location,
            "account_age_months": account_age_months,
            TARGET_COLUMN: is_risky,
        }
    )

    return df


def load_or_create_dataset(
    filepath: Path = DEFAULT_DATA_PATH,
    n_samples: int = 3000,
    force_regenerate: bool = False,
) -> pd.DataFrame:
    """Load the sample dataset from disk, or generate and save it on first run."""
    filepath = Path(filepath)
    if filepath.exists() and not force_regenerate:
        return pd.read_csv(filepath)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    df = generate_sample_dataset(n_samples=n_samples)
    df.to_csv(filepath, index=False)
    return df


if __name__ == "__main__":
    dataset = load_or_create_dataset(force_regenerate=True)
    total = len(dataset)
    risky_count = int(dataset[TARGET_COLUMN].sum())
    safe_count = total - risky_count
    risky_pct = (risky_count / total) * 100.0

    print("Sample Financial Dataset Ready!")
    print(f"Saved to: {DEFAULT_DATA_PATH}")
    print(f"Total records: {total:,}")
    print(f"Safe cases:    {safe_count:,} ({100.0 - risky_pct:.1f}%)")
    print(f"Risky cases:   {risky_count:,} ({risky_pct:.1f}%)")
