"""Agentic AI Risk Investigator powered by the Gemini API (google-genai).

Connects Gemini (`gemini-3.8-flash`) to local Python tools so the AI can
actively test what-if scenarios against our trained Random Forest and Neural
Network models, check similar cases in the sample dataset, and explain next
steps in plain English.

Supports both:
- Standard Gemini Developer API keys (AIza...) via the Interactions API.
- Vertex AI Express Mode API keys (AQ....) via `vertexai=True` and `generate_content`.
"""

import json
import os
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from google import genai
from google.genai import types

from data_generator import FEATURE_COLUMNS, TARGET_COLUMN, load_or_create_dataset
from explainer import explain_risk_reasons, format_hour, get_risk_status
from train_models import ensure_models_ready

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
REQUEST_TIMEOUT_SECONDS = 25.0
REQUEST_TIMEOUT_MS = int(REQUEST_TIMEOUT_SECONDS * 1000)

SYSTEM_INSTRUCTION = (
    "You are a friendly, helpful Risk Investigator assistant inside the "
    "'Fraud & Loan Default Early-Warning Engine'. Your job is to help everyday, "
    "non-technical users understand loan and transaction risks in plain, clear "
    "English (no heavy math or data-science jargon). "
    "Use your tools whenever checking 'what-if' changes, comparing with past cases, "
    "or drafting a customer message. Keep answers concise, practical, and easy to read."
)


def resolve_api_key(user_supplied_key: str = "") -> str:
    """Return a Gemini API key from the UI field or the GEMINI_API_KEY env var."""
    cleaned = (user_supplied_key or "").strip()
    if not cleaned:
        cleaned = os.environ.get("GEMINI_API_KEY", "").strip()
    if cleaned.startswith("GEMINI_API_KEY="):
        cleaned = cleaned[len("GEMINI_API_KEY=") :].strip()
    return cleaned.strip('"').strip("'").strip()


def _is_vertex_express_key(api_key: str) -> bool:
    """Vertex AI Express Mode API keys begin with 'AQ.'."""
    return api_key.startswith("AQ.")


def _simulate_what_if_scenario(
    base_inputs: Dict[str, Any],
    monthly_income: Optional[float] = None,
    loan_amount: Optional[float] = None,
    credit_score: Optional[int] = None,
    missed_payments: Optional[int] = None,
    transaction_amount: Optional[float] = None,
    transaction_hour: Optional[int] = None,
    unusual_location: Optional[int] = None,
    account_age_months: Optional[int] = None,
) -> Dict[str, Any]:
    """Run our trained Random Forest and Neural Network on a modified scenario."""
    rf_model, nn_model, _ = ensure_models_ready()

    scenario = dict(base_inputs)
    overrides = {
        "monthly_income": monthly_income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "missed_payments": missed_payments,
        "transaction_amount": transaction_amount,
        "transaction_hour": transaction_hour,
        "unusual_location": unusual_location,
        "account_age_months": account_age_months,
    }
    for key, val in overrides.items():
        if val is not None:
            scenario[key] = val

    input_df = pd.DataFrame([scenario], columns=FEATURE_COLUMNS)
    rf_score = round(float(rf_model.predict_proba(input_df)[0][1]) * 100.0, 1)
    nn_score = round(float(nn_model.predict_proba(input_df)[0][1]) * 100.0, 1)
    combined_score = round((rf_score + nn_score) / 2.0, 1)

    status = get_risk_status(combined_score)
    reasons = explain_risk_reasons(scenario, combined_score)

    return {
        "tested_inputs": scenario,
        "combined_risk_score_pct": combined_score,
        "random_forest_score_pct": rf_score,
        "neural_network_score_pct": nn_score,
        "status_badge": status["badge_text"],
        "plain_english_reasons": reasons,
    }


def _lookup_similar_historical_cases(
    monthly_income: float,
    credit_score: int,
    missed_payments: int,
) -> Dict[str, Any]:
    """Find similar borrowers in the built-in sample dataset and summarize outcomes."""
    df = load_or_create_dataset()

    income_low = monthly_income * 0.7
    income_high = monthly_income * 1.3
    score_low = credit_score - 55
    score_high = credit_score + 55
    missed_low = max(0, missed_payments - 1)
    missed_high = missed_payments + 1

    similar = df[
        (df["monthly_income"].between(income_low, income_high))
        & (df["credit_score"].between(score_low, score_high))
        & (df["missed_payments"].between(missed_low, missed_high))
    ]

    if len(similar) < 10:
        similar = df[
            (df["credit_score"].between(credit_score - 80, credit_score + 80))
            & (df["missed_payments"].between(missed_low, missed_high))
        ]

    total_found = int(len(similar))
    if total_found == 0:
        return {
            "similar_cases_found": 0,
            "message": "No closely matching historical records found in sample data.",
        }

    risky_count = int(similar[TARGET_COLUMN].sum())
    safe_count = total_found - risky_count
    risky_rate_pct = round((risky_count / total_found) * 100.0, 1)

    return {
        "similar_cases_found": total_found,
        "safe_cases": safe_count,
        "risky_cases": risky_count,
        "historical_risk_rate_pct": risky_rate_pct,
        "average_loan_amount_in_group": round(float(similar["loan_amount"].mean()), 0),
    }


def _get_message_guidelines(risk_level: str, key_reasons: List[str]) -> Dict[str, Any]:
    """Provide structured guidance and key points for drafting a customer message."""
    return {
        "risk_level": risk_level,
        "points_to_cover": key_reasons,
        "tone": "Polite, calm, respectful, and jargon-free",
    }


TOOL_DECLARATIONS = [
    {
        "type": "function",
        "name": "simulate_what_if_scenario",
        "description": (
            "Test how changing one or more loan or transaction details affects the "
            "0-100% risk score using the project's Random Forest and Neural Network models. "
            "Only pass the fields you want to change from the current case."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_income": {"type": "number", "description": "Monthly income in USD (1500-18000)."},
                "loan_amount": {"type": "number", "description": "Requested loan amount in USD (500-60000)."},
                "credit_score": {"type": "integer", "description": "Credit score (300-850)."},
                "missed_payments": {"type": "integer", "description": "Past missed payments (0-10)."},
                "transaction_amount": {"type": "number", "description": "Transaction amount in USD (20-15000)."},
                "transaction_hour": {"type": "integer", "description": "Hour of day 0-23."},
                "unusual_location": {"type": "integer", "description": "0 for usual device/place, 1 for unusual."},
                "account_age_months": {"type": "integer", "description": "Account age in months (1-180)."},
            },
        },
    },
    {
        "type": "function",
        "name": "lookup_similar_historical_cases",
        "description": (
            "Search the built-in historical sample dataset for borrowers with similar "
            "income, credit score, and missed payments to see how often similar cases "
            "turned out Safe vs Risky."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "monthly_income": {"type": "number", "description": "Monthly income in USD."},
                "credit_score": {"type": "integer", "description": "Credit score (300-850)."},
                "missed_payments": {"type": "integer", "description": "Past missed payments."},
            },
            "required": ["monthly_income", "credit_score", "missed_payments"],
        },
    },
    {
        "type": "function",
        "name": "get_message_guidelines",
        "description": (
            "Get tone and key points for drafting a polite message to the customer "
            "explaining next steps (approval, verification, or temporary hold)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "risk_level": {"type": "string", "description": "Safe, Needs Review, or High Risk."},
                "key_reasons": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Main plain-English reasons behind the score.",
                },
            },
            "required": ["risk_level", "key_reasons"],
        },
    },
]


def _execute_tool(
    name: str,
    arguments: Dict[str, Any],
    current_inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """Dispatch a model function call to the matching local Python tool."""
    if name == "simulate_what_if_scenario":
        return _simulate_what_if_scenario(base_inputs=current_inputs, **arguments)
    if name == "lookup_similar_historical_cases":
        return _lookup_similar_historical_cases(**arguments)
    if name == "get_message_guidelines":
        return _get_message_guidelines(**arguments)
    return {"error": f"Unknown tool: {name}"}


def _describe_tool_action(name: str, arguments: Dict[str, Any], result: Dict[str, Any]) -> str:
    """Create a plain-English summary line for a tool call shown in the UI."""
    if name == "simulate_what_if_scenario":
        changes = ", ".join(
            f"{k.replace('_', ' ')} = {v}"
            for k, v in arguments.items()
            if v is not None
        )
        score = result.get("combined_risk_score_pct", "?")
        badge = result.get("status_badge", "")
        return f"Tested what-if ({changes or 'current values'}) → {score}% ({badge})"
    if name == "lookup_similar_historical_cases":
        found = result.get("similar_cases_found", 0)
        rate = result.get("historical_risk_rate_pct", "?")
        return f"Checked {found} similar past cases in sample data → {rate}% were risky"
    if name == "get_message_guidelines":
        return f"Prepared customer communication guidelines for '{result.get('risk_level', '')}'"
    return f"Ran {name}"


def _build_case_context(
    user_question: str,
    current_inputs: Dict[str, Any],
    current_scores: Dict[str, float],
) -> str:
    """Format current loan/transaction values and ML scores into a clear prompt."""
    status = get_risk_status(current_scores["combined_score"])
    reasons = explain_risk_reasons(current_inputs, current_scores["combined_score"])

    return (
        "Current Case Details:\n"
        f"- Monthly Income: ${current_inputs['monthly_income']:,.0f}\n"
        f"- Requested Loan Amount: ${current_inputs['loan_amount']:,.0f}\n"
        f"- Credit Score: {current_inputs['credit_score']}\n"
        f"- Past Missed Payments: {current_inputs['missed_payments']}\n"
        f"- Recent Transaction Amount: ${current_inputs['transaction_amount']:,.0f}\n"
        f"- Transaction Time: {format_hour(current_inputs['transaction_hour'])}\n"
        f"- Unusual Location / New Device: {'Yes' if current_inputs['unusual_location'] else 'No'}\n"
        f"- Customer Account Age: {current_inputs['account_age_months']} months\n\n"
        "Current ML Model Scores:\n"
        f"- Combined Risk Score: {current_scores['combined_score']}% ({status['badge_text']})\n"
        f"- Baseline (Random Forest): {current_scores['rf_score']}%\n"
        f"- Neural Network (MLP): {current_scores['nn_score']}%\n"
        f"- Main Reasons: {'; '.join(reasons)}\n\n"
        f"User Question: {user_question}"
    )


def _extract_interaction_text(interaction: Any) -> str:
    """Safely extract text from an Interaction response object."""
    direct_text = (getattr(interaction, "output_text", None) or "").strip()
    if direct_text:
        return direct_text

    # Fallback: check trailing model_output steps if output_text was unset
    collected: List[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for part in getattr(step, "content", None) or []:
                text_val = getattr(part, "text", None)
                if text_val:
                    collected.append(text_val.strip())
    return "\n\n".join(t for t in collected if t).strip()


def _run_with_interactions_api(
    api_key: str,
    case_context: str,
    current_inputs: Dict[str, Any],
    previous_interaction_id: Optional[str],
    max_turns: int,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run the agentic tool loop using the Gemini Interactions API."""
    http_opts = types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=2),
    )
    client = genai.Client(api_key=api_key, http_options=http_opts)

    if on_progress:
        on_progress("Sending case details to Gemini...")

    create_kwargs: Dict[str, Any] = {
        "model": DEFAULT_GEMINI_MODEL,
        "input": case_context,
        "tools": TOOL_DECLARATIONS,
        "system_instruction": SYSTEM_INSTRUCTION,
        "timeout": REQUEST_TIMEOUT_SECONDS,
    }
    if previous_interaction_id:
        create_kwargs["previous_interaction_id"] = previous_interaction_id

    interaction = client.interactions.create(**create_kwargs)
    tool_actions: List[str] = []

    for _ in range(max_turns):
        if getattr(interaction, "status", None) == "failed":
            raise RuntimeError(f"Gemini reported a failed interaction: {getattr(interaction, 'errors', None)}")

        function_calls = [
            step for step in (getattr(interaction, "steps", None) or []) if step.type == "function_call"
        ]
        if not function_calls:
            break

        tool_results_input = []
        for fc_step in function_calls:
            args = dict(fc_step.arguments or {})
            result = _execute_tool(fc_step.name, args, current_inputs)
            action_desc = _describe_tool_action(fc_step.name, args, result)
            tool_actions.append(action_desc)
            if on_progress:
                on_progress(action_desc)
            tool_results_input.append(
                {
                    "type": "function_result",
                    "name": fc_step.name,
                    "call_id": fc_step.id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )

        interaction = client.interactions.create(
            model=DEFAULT_GEMINI_MODEL,
            input=tool_results_input,
            tools=TOOL_DECLARATIONS,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=interaction.id,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )

    answer_text = _extract_interaction_text(interaction)
    if not answer_text:
        raise RuntimeError(
            "Gemini completed the request without returning text. Please try again."
        )

    return {
        "answer": answer_text,
        "tool_actions": tool_actions,
        "interaction_id": getattr(interaction, "id", None),
    }


def _run_with_vertex_express(
    api_key: str,
    case_context: str,
    current_inputs: Dict[str, Any],
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run the agentic tool loop via Vertex AI Express (`AQ.` keys) and generate_content."""
    http_opts = types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=2),
    )
    client = genai.Client(api_key=api_key, vertexai=True, http_options=http_opts)
    tool_actions: List[str] = []

    def simulate_what_if_scenario(
        monthly_income: Optional[float] = None,
        loan_amount: Optional[float] = None,
        credit_score: Optional[int] = None,
        missed_payments: Optional[int] = None,
        transaction_amount: Optional[float] = None,
        transaction_hour: Optional[int] = None,
        unusual_location: Optional[int] = None,
        account_age_months: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Test how changing loan or transaction details affects the 0-100% risk score."""
        args = {
            "monthly_income": monthly_income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "missed_payments": missed_payments,
            "transaction_amount": transaction_amount,
            "transaction_hour": transaction_hour,
            "unusual_location": unusual_location,
            "account_age_months": account_age_months,
        }
        result = _simulate_what_if_scenario(base_inputs=current_inputs, **args)
        action_desc = _describe_tool_action("simulate_what_if_scenario", args, result)
        tool_actions.append(action_desc)
        if on_progress:
            on_progress(action_desc)
        return result

    def lookup_similar_historical_cases(
        monthly_income: float,
        credit_score: int,
        missed_payments: int,
    ) -> Dict[str, Any]:
        """Search sample history for borrowers with similar income, credit, and missed payments."""
        args = {
            "monthly_income": monthly_income,
            "credit_score": credit_score,
            "missed_payments": missed_payments,
        }
        result = _lookup_similar_historical_cases(**args)
        action_desc = _describe_tool_action("lookup_similar_historical_cases", args, result)
        tool_actions.append(action_desc)
        if on_progress:
            on_progress(action_desc)
        return result

    def get_message_guidelines(risk_level: str, key_reasons: List[str]) -> Dict[str, Any]:
        """Get tone and talking points for a polite customer message."""
        args = {"risk_level": risk_level, "key_reasons": key_reasons}
        result = _get_message_guidelines(**args)
        action_desc = _describe_tool_action("get_message_guidelines", args, result)
        tool_actions.append(action_desc)
        if on_progress:
            on_progress(action_desc)
        return result

    if on_progress:
        on_progress("Sending case details to Gemini (Vertex AI Express)...")

    response = client.models.generate_content(
        model=DEFAULT_GEMINI_MODEL,
        contents=case_context,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                simulate_what_if_scenario,
                lookup_similar_historical_cases,
                get_message_guidelines,
            ],
        ),
    )

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        raise RuntimeError(
            "Gemini completed the request without returning text. Please try again."
        )

    return {
        "answer": answer_text,
        "tool_actions": tool_actions,
        "interaction_id": None,
    }


def run_risk_agent(
    user_question: str,
    current_inputs: Dict[str, Any],
    current_scores: Dict[str, float],
    api_key: str,
    previous_interaction_id: Optional[str] = None,
    max_turns: int = 6,
    on_progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run an agentic investigation loop using Gemini and local risk tools."""
    resolved_key = resolve_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "Missing Gemini API key. Paste your key in the sidebar or set GEMINI_API_KEY."
        )

    case_context = _build_case_context(user_question, current_inputs, current_scores)

    if _is_vertex_express_key(resolved_key):
        return _run_with_vertex_express(
            api_key=resolved_key,
            case_context=case_context,
            current_inputs=current_inputs,
            on_progress=on_progress,
        )

    try:
        return _run_with_interactions_api(
            api_key=resolved_key,
            case_context=case_context,
            current_inputs=current_inputs,
            previous_interaction_id=previous_interaction_id,
            max_turns=max_turns,
            on_progress=on_progress,
        )
    except Exception as exc:
        if "ACCESS_TOKEN_TYPE_UNSUPPORTED" in str(exc):
            return _run_with_vertex_express(
                api_key=resolved_key,
                case_context=case_context,
                current_inputs=current_inputs,
                on_progress=on_progress,
            )
        raise
