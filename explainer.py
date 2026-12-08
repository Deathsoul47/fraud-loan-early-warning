"""Plain-English risk explanations and status helpers.

Translates numeric risk probabilities and raw input fields into everyday
language so anyone can understand why a loan or transaction was flagged.
"""

from typing import Dict, List


def format_hour(hour: int) -> str:
    """Convert a 24-hour integer (0-23) into a friendly 12-hour clock string."""
    hour = int(hour) % 24
    if hour == 0:
        return "12:00 AM (Midnight)"
    if hour < 12:
        return f"{hour}:00 AM"
    if hour == 12:
        return "12:00 PM (Noon)"
    return f"{hour - 12}:00 PM"


def get_risk_status(risk_score_pct: float) -> Dict[str, str]:
    """Map a 0-100 risk score to a plain-English status badge and next step."""
    if risk_score_pct < 35.0:
        return {
            "label": "Safe",
            "level": "Low Risk",
            "badge_text": "Safe (Low Risk)",
            "emoji": "✅",
            "color": "#15803d",
            "bg_color": "#dcfce7",
            "border_color": "#86efac",
            "guidance": (
                "Everything looks healthy. This loan application or payment "
                "can be approved normally."
            ),
        }
    if risk_score_pct < 65.0:
        return {
            "label": "Needs Review",
            "level": "Medium Risk",
            "badge_text": "Needs Review (Medium Risk)",
            "emoji": "⚠️",
            "color": "#b45309",
            "bg_color": "#fef3c7",
            "border_color": "#fcd34d",
            "guidance": (
                "A few warning signs stood out. Consider asking for quick income "
                "proof or confirming the customer's identity before approving."
            ),
        }
    return {
        "label": "High Risk",
        "level": "High Risk",
        "badge_text": "High Risk",
        "emoji": "🚨",
        "color": "#b91c1c",
        "bg_color": "#fee2e2",
        "border_color": "#fca5a5",
        "guidance": (
            "Strong warning signs detected. Pause this loan or transaction and "
            "verify directly with the customer before taking action."
        ),
    }


def explain_risk_reasons(inputs: Dict[str, float], risk_score_pct: float) -> List[str]:
    """Return a short, plain-English list of reasons behind the risk score."""
    income = max(float(inputs["monthly_income"]), 1.0)
    loan = float(inputs["loan_amount"])
    credit = int(inputs["credit_score"])
    missed = int(inputs["missed_payments"])
    tx_amount = float(inputs["transaction_amount"])
    hour = int(inputs["transaction_hour"])
    unusual_loc = int(inputs["unusual_location"])
    account_months = int(inputs["account_age_months"])

    loan_to_income = loan / income
    tx_to_income = tx_amount / income
    is_late_night = 0 <= hour <= 5
    time_str = format_hour(hour)

    warning_reasons: List[str] = []

    if loan_to_income >= 6.0:
        warning_reasons.append(
            f"Loan amount is very high compared to monthly income "
            f"(${loan:,.0f} requested vs. ${income:,.0f}/month)."
        )
    elif loan_to_income >= 4.0:
        warning_reasons.append(
            f"Loan amount is somewhat high compared to monthly income "
            f"(${loan:,.0f} requested vs. ${income:,.0f}/month)."
        )

    if missed >= 3:
        warning_reasons.append(
            f"Multiple past missed payments ({missed} missed payments in the last 2 years)."
        )
    elif missed >= 1:
        plural = "payment" if missed == 1 else "payments"
        warning_reasons.append(
            f"History shows {missed} past missed {plural}."
        )

    if credit < 580:
        warning_reasons.append(
            f"Low credit score ({credit}), which often signals past repayment trouble."
        )
    elif credit < 660:
        warning_reasons.append(
            f"Below-average credit score ({credit})."
        )

    if unusual_loc == 1 and is_late_night:
        warning_reasons.append(
            f"Transaction happened late at night ({time_str}) from a new or unusual location."
        )
    else:
        if unusual_loc == 1:
            warning_reasons.append(
                "Transaction came from an unusual location or a brand-new device."
            )
        if is_late_night:
            warning_reasons.append(
                f"Transaction happened at an unusual late-night hour ({time_str})."
            )

    if tx_to_income >= 0.75 or tx_amount >= 3500:
        warning_reasons.append(
            f"Recent transaction (${tx_amount:,.0f}) is unusually large compared to monthly income."
        )
    elif tx_to_income >= 0.35:
        warning_reasons.append(
            f"Recent transaction (${tx_amount:,.0f}) is fairly large for a single payment."
        )

    if account_months < 6:
        unit = "month" if account_months == 1 else "months"
        warning_reasons.append(
            f"Very new customer account (only {account_months} {unit} old)."
        )

    if warning_reasons and risk_score_pct >= 35.0:
        return warning_reasons[:4]

    # When the case is low risk (or has very few warnings), highlight reassuring signs
    positive_reasons: List[str] = []
    if missed == 0:
        positive_reasons.append("Clean repayment record with zero past missed payments.")
    if credit >= 700:
        positive_reasons.append(f"Strong credit score ({credit}).")
    if loan_to_income < 3.5:
        positive_reasons.append(
            "Requested loan amount fits comfortably within monthly income."
        )
    if unusual_loc == 0 and not is_late_night:
        positive_reasons.append(
            f"Normal transaction time ({time_str}) from a familiar location and device."
        )
    if account_months >= 24:
        positive_reasons.append(
            f"Long-standing customer account ({account_months} months)."
        )

    combined = warning_reasons + positive_reasons
    return combined[:4] if combined else ["No major risk flags detected."]
