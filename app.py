"""Streamlit web interface for the Fraud & Loan Default Early-Warning Engine.

Designed for everyday, non-technical users with plain-English risk levels,
clear reasons behind every score, and one-click preset examples.
"""

from typing import Dict

import pandas as pd
import streamlit as st

from agent import resolve_api_key, run_risk_agent
from data_generator import FEATURE_COLUMNS, load_or_create_dataset
from explainer import explain_risk_reasons, format_hour, get_risk_status
from train_models import ensure_models_ready, train_and_save_models

st.set_page_config(
    page_title="Fraud & Loan Default Early-Warning Engine",
    page_icon="🛡️",
    layout="wide",
)

PRESETS: Dict[str, Dict[str, int]] = {
    "normal": {
        "monthly_income": 6500,
        "loan_amount": 10000,
        "credit_score": 760,
        "missed_payments": 0,
        "transaction_amount": 180,
        "transaction_hour": 14,
        "unusual_location": 0,
        "account_age_months": 48,
    },
    "borderline": {
        "monthly_income": 3600,
        "loan_amount": 21000,
        "credit_score": 605,
        "missed_payments": 2,
        "transaction_amount": 1800,
        "transaction_hour": 22,
        "unusual_location": 0,
        "account_age_months": 9,
    },
    "high_risk": {
        "monthly_income": 2400,
        "loan_amount": 28000,
        "credit_score": 510,
        "missed_payments": 4,
        "transaction_amount": 4800,
        "transaction_hour": 2,
        "unusual_location": 1,
        "account_age_months": 3,
    },
}

FRIENDLY_COLUMN_NAMES = {
    "monthly_income": "Monthly Income ($)",
    "loan_amount": "Loan Amount ($)",
    "credit_score": "Credit Score",
    "missed_payments": "Past Missed Payments",
    "transaction_amount": "Transaction Amount ($)",
    "transaction_hour": "Transaction Hour (0-23)",
    "unusual_location": "Unusual Location / New Device",
    "account_age_months": "Account Age (Months)",
}


def init_session_defaults() -> None:
    """Initialize input widget state with the Normal Borrower preset."""
    for field, default_value in PRESETS["normal"].items():
        if field not in st.session_state:
            st.session_state[field] = default_value
    if "agent_history" not in st.session_state:
        st.session_state["agent_history"] = []
    if "agent_interaction_id" not in st.session_state:
        st.session_state["agent_interaction_id"] = None


def apply_preset(preset_key: str) -> None:
    """Update all input fields when a user clicks one of the preset buttons."""
    for field, value in PRESETS[preset_key].items():
        st.session_state[field] = value


@st.cache_resource
def load_models_and_report():
    """Load (or auto-train on first launch) both models and their comparison report."""
    return ensure_models_ready()


def predict_risk_scores(rf_model, nn_model, user_inputs: Dict[str, int]) -> Dict[str, float]:
    """Return 0-100 risk scores from the Random Forest, Neural Network, and average."""
    input_df = pd.DataFrame([user_inputs], columns=FEATURE_COLUMNS)
    rf_prob = float(rf_model.predict_proba(input_df)[0][1]) * 100.0
    nn_prob = float(nn_model.predict_proba(input_df)[0][1]) * 100.0
    combined_prob = (rf_prob + nn_prob) / 2.0
    return {
        "rf_score": round(rf_prob, 1),
        "nn_score": round(nn_prob, 1),
        "combined_score": round(combined_prob, 1),
    }


def main() -> None:
    init_session_defaults()
    rf_model, nn_model, report = load_models_and_report()

    # Sidebar: Optional Gemini API key for the Agentic AI Risk Investigator
    with st.sidebar:
        st.header("🤖 AI Agent Settings")
        sidebar_api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste key or set GEMINI_API_KEY",
            help="Kept only in memory for this session and never written to disk.",
        )
        active_api_key = resolve_api_key(sidebar_api_key)
        if active_api_key:
            st.success("Gemini API key detected — AI Investigator is ready.")
        else:
            st.info(
                "Optional: Paste a Gemini API key from Google AI Studio "
                "(https://aistudio.google.com/) to unlock the AI Risk Investigator. "
                "The ML Risk Checker works offline without a key."
            )

    st.title("🛡️ Fraud & Loan Default Early-Warning Engine")
    st.markdown(
        "Check whether a loan application or payment looks **Safe**, **Needs Review**, "
        "or is **High Risk** — with clear, everyday reasons."
    )

    # One-click presets so anyone can test immediately
    st.markdown("#### Try a Quick Example")
    preset_col1, preset_col2, preset_col3, _ = st.columns([1, 1, 1, 1.5])
    with preset_col1:
        st.button(
            "✅ Normal Borrower",
            width="stretch",
            on_click=apply_preset,
            args=("normal",),
        )
    with preset_col2:
        st.button(
            "⚠️ Borderline Case",
            width="stretch",
            on_click=apply_preset,
            args=("borderline",),
        )
    with preset_col3:
        st.button(
            "🚨 High-Risk Alert",
            width="stretch",
            on_click=apply_preset,
            args=("high_risk",),
        )

    tab_checker, tab_models = st.tabs(
        ["🔍 Risk Checker", "📊 How the Models Perform & Sample Data"]
    )

    with tab_checker:
        left_col, right_col = st.columns([1.05, 1.0], gap="large")

        with left_col:
            st.subheader("1. Enter Loan & Transaction Details")

            st.slider(
                "Monthly Income ($)",
                min_value=1500,
                max_value=18000,
                step=100,
                key="monthly_income",
                help="How much the person earns per month before or after tax.",
            )
            st.slider(
                "Requested Loan Amount ($)",
                min_value=500,
                max_value=60000,
                step=500,
                key="loan_amount",
                help="Total loan amount requested.",
            )
            st.slider(
                "Credit Score",
                min_value=300,
                max_value=850,
                step=5,
                key="credit_score",
                help="Standard credit score from 300 (very low) to 850 (excellent).",
            )
            st.slider(
                "Past Missed Payments (last 2 years)",
                min_value=0,
                max_value=10,
                step=1,
                key="missed_payments",
                help="Number of loan or bill payments missed recently.",
            )
            st.slider(
                "Recent Transaction Amount ($)",
                min_value=20,
                max_value=15000,
                step=20,
                key="transaction_amount",
                help="Size of the payment or purchase being checked.",
            )
            st.slider(
                "Transaction Time of Day (Hour 0–23)",
                min_value=0,
                max_value=23,
                step=1,
                key="transaction_hour",
                help="0 is Midnight, 12 is Noon, 23 is 11 PM.",
            )
            st.caption(
                f"Selected time: **{format_hour(st.session_state['transaction_hour'])}**"
            )

            location_choice = st.radio(
                "Unusual Location or New Device?",
                options=[0, 1],
                format_func=lambda v: (
                    "No — Usual city and familiar device"
                    if v == 0
                    else "Yes — New device or unusual location"
                ),
                index=st.session_state["unusual_location"],
                horizontal=True,
                key="unusual_location",
            )

            st.slider(
                "Customer Account Age (Months)",
                min_value=1,
                max_value=180,
                step=1,
                key="account_age_months",
                help="How many months this person has been a customer.",
            )

        user_inputs = {
            "monthly_income": st.session_state["monthly_income"],
            "loan_amount": st.session_state["loan_amount"],
            "credit_score": st.session_state["credit_score"],
            "missed_payments": st.session_state["missed_payments"],
            "transaction_amount": st.session_state["transaction_amount"],
            "transaction_hour": st.session_state["transaction_hour"],
            "unusual_location": location_choice,
            "account_age_months": st.session_state["account_age_months"],
        }

        scores = predict_risk_scores(rf_model, nn_model, user_inputs)

        with right_col:
            st.subheader("2. Early-Warning Result")

            scoring_mode = st.selectbox(
                "Which model should drive the main score?",
                options=[
                    "Combined Score (Neural Network + Baseline)",
                    "Neural Network (MLP)",
                    "Baseline Model (Random Forest)",
                ],
                index=0,
            )

            if scoring_mode.startswith("Neural"):
                active_score = scores["nn_score"]
            elif scoring_mode.startswith("Baseline"):
                active_score = scores["rf_score"]
            else:
                active_score = scores["combined_score"]

            status = get_risk_status(active_score)

            # Plain-English status badge and Risk Score card
            st.markdown(
                f"""
                <div style="
                    background-color: {status['bg_color']};
                    border: 2px solid {status['border_color']};
                    border-radius: 12px;
                    padding: 20px;
                    margin-bottom: 16px;
                ">
                    <div style="font-size: 15px; font-weight: 600; color: {status['color']};">
                        {status['emoji']} STATUS: {status['badge_text'].upper()}
                    </div>
                    <div style="font-size: 42px; font-weight: 800; color: #111827; margin: 6px 0;">
                        Risk Score: {active_score:.0f}%
                    </div>
                    <div style="font-size: 15px; color: #1f2937;">
                        {status['guidance']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.progress(min(max(active_score / 100.0, 0.0), 1.0))

            # Plain-English reasons
            st.markdown("#### Why This Score Looks Like This")
            reasons = explain_risk_reasons(user_inputs, active_score)
            for reason in reasons:
                st.markdown(f"- {reason}")

            st.divider()
            st.markdown("#### What Each Model Predicted")
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                rf_status = get_risk_status(scores["rf_score"])
                st.metric(
                    label="Baseline (Random Forest)",
                    value=f"{scores['rf_score']:.0f}% Risk",
                    delta=rf_status["badge_text"],
                    delta_color="off",
                )
            with m_col2:
                nn_status = get_risk_status(scores["nn_score"])
                st.metric(
                    label="Neural Network (MLP)",
                    value=f"{scores['nn_score']:.0f}% Risk",
                    delta=nn_status["badge_text"],
                    delta_color="off",
                )

        st.divider()
        st.subheader("🤖 AI Risk Investigator (Agentic Assistant)")
        st.caption(
            "Ask follow-up questions in plain English. The AI Agent can test "
            "what-if scenarios with your models, check similar past cases, and "
            "draft customer messages."
        )

        if not active_api_key:
            st.info(
                "Add your Gemini API key in the left sidebar (or set the "
                "`GEMINI_API_KEY` environment variable) to ask the AI Agent questions."
            )
        else:
            q_col1, q_col2, q_col3 = st.columns(3)
            chosen_prompt = None
            with q_col1:
                if st.button("🔍 How can this case become Safe?", width="stretch"):
                    chosen_prompt = (
                        "What changes (such as a smaller loan amount or better credit) "
                        "would bring this case into the Safe (Low Risk) range? "
                        "Please test a realistic option with your simulation tool."
                    )
            with q_col2:
                if st.button("📊 Compare with similar past cases", width="stretch"):
                    chosen_prompt = (
                        "Check our historical sample data for borrowers with a similar "
                        "profile and explain how often they were Safe vs. Risky."
                    )
            with q_col3:
                if st.button("✉️ Draft a polite customer message", width="stretch"):
                    chosen_prompt = (
                        "Draft a short, polite message to the customer explaining the "
                        "status and next step in plain, friendly English."
                    )

            with st.form("agent_question_form", clear_on_submit=True):
                custom_question = st.text_input(
                    "Or ask your own question:",
                    placeholder="e.g., What if they request $12,000 instead of the current loan amount?",
                )
                submitted = st.form_submit_button("Ask AI Agent")
                if submitted and custom_question.strip():
                    chosen_prompt = custom_question.strip()

            if chosen_prompt:
                with st.status("🤖 AI Agent is investigating this case...", expanded=True) as status_box:
                    try:
                        agent_result = run_risk_agent(
                            user_question=chosen_prompt,
                            current_inputs=user_inputs,
                            current_scores=scores,
                            api_key=active_api_key,
                            previous_interaction_id=st.session_state["agent_interaction_id"],
                            on_progress=lambda msg: status_box.write(f"• {msg}"),
                        )
                        st.session_state["agent_interaction_id"] = agent_result["interaction_id"]
                        st.session_state["agent_history"].append(
                            {
                                "question": chosen_prompt,
                                "tool_actions": agent_result["tool_actions"],
                                "answer": agent_result["answer"],
                            }
                        )
                        status_box.update(
                            label="✅ Investigation complete!",
                            state="complete",
                            expanded=False,
                        )
                    except Exception as exc:
                        status_box.update(
                            label="⚠️ Could not finish AI investigation",
                            state="error",
                            expanded=True,
                        )
                        st.error(
                            f"Could not get a reply from Gemini ({type(exc).__name__}): {exc}"
                        )
                        st.caption(
                            "Tip: Double-check that you pasted your complete API key in the "
                            "sidebar (no extra spaces) and that your internet connection allows "
                            "requests to Google AI / Vertex AI."
                        )

            if st.session_state["agent_history"]:
                for entry in reversed(st.session_state["agent_history"]):
                    with st.container(border=True):
                        st.markdown(f"**You asked:** {entry['question']}")
                        if entry["tool_actions"]:
                            with st.expander("🛠️ Steps the AI Agent took", expanded=False):
                                for action_line in entry["tool_actions"]:
                                    st.markdown(f"- {action_line}")
                        st.markdown(entry["answer"])

                if st.button("Clear AI Conversation"):
                    st.session_state["agent_history"] = []
                    st.session_state["agent_interaction_id"] = None
                    st.rerun()

    with tab_models:
        st.subheader("How Both Models Were Tested (In Plain English)")
        st.info(report["plain_english_summary"])

        stats = report["dataset_stats"]
        rf_m = report["models"]["random_forest"]
        nn_m = report["models"]["neural_network"]

        s1, s2, s3 = st.columns(3)
        s1.metric("Total Sample Records", f"{stats['total_records']:,}")
        s2.metric("Safe Cases", f"{stats['safe_records']:,}")
        s3.metric(
            "Risky Cases",
            f"{stats['risky_records']:,}",
            delta=f"{stats['risky_pct']}% of data (imbalanced)",
            delta_color="off",
        )

        st.markdown("#### Model Comparison on Unseen Test Cases")
        comparison_df = pd.DataFrame(
            [
                {
                    "Model": rf_m["model_name"],
                    "Overall Accuracy": f"{rf_m['accuracy_pct']}%",
                    "Risky Cases Caught": (
                        f"{rf_m['risky_caught_pct']}% "
                        f"({rf_m['caught_risks']}/{rf_m['total_risky_in_test']})"
                    ),
                    "False Alarms": (
                        f"{rf_m['false_alarm_pct']}% "
                        f"({rf_m['false_alarms']}/{rf_m['total_safe_in_test']})"
                    ),
                },
                {
                    "Model": nn_m["model_name"],
                    "Overall Accuracy": f"{nn_m['accuracy_pct']}%",
                    "Risky Cases Caught": (
                        f"{nn_m['risky_caught_pct']}% "
                        f"({nn_m['caught_risks']}/{nn_m['total_risky_in_test']})"
                    ),
                    "False Alarms": (
                        f"{nn_m['false_alarm_pct']}% "
                        f"({nn_m['false_alarms']}/{nn_m['total_safe_in_test']})"
                    ),
                },
            ]
        )
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        st.markdown("#### What Matters Most When Spotting Risk")
        importance_items = [
            {
                "Factor": FRIENDLY_COLUMN_NAMES[col],
                "Importance (%)": pct,
            }
            for col, pct in report["feature_importance_pct"].items()
        ]
        importance_df = (
            pd.DataFrame(importance_items)
            .sort_values("Importance (%)", ascending=False)
            .set_index("Factor")
        )
        st.bar_chart(importance_df)

        with st.expander("Preview Built-In Sample Data (First 20 Rows)"):
            sample_df = load_or_create_dataset().head(20).copy()
            sample_df["Outcome"] = sample_df["is_risky"].map(
                {0: "Safe", 1: "Risky"}
            )
            display_df = sample_df.drop(columns=["is_risky"]).rename(
                columns=FRIENDLY_COLUMN_NAMES
            )
            st.dataframe(display_df, width="stretch", hide_index=True)

        if st.button("🔄 Generate Fresh Sample Data & Retrain Models"):
            with st.spinner("Generating sample records and retraining both models..."):
                train_and_save_models(force_regenerate_data=True)
                load_models_and_report.clear()
            st.success("Fresh sample data generated and models retrained!")
            st.rerun()


if __name__ == "__main__":
    main()
