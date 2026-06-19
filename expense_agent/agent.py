# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any
from pydantic import BaseModel, Field

from google.adk.workflow import Workflow, node, START
from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.agents.context import Context

from expense_agent import config


# ----------------------------------------------------
# 1. Pydantic Schemas for Workflow I/O & State
# ----------------------------------------------------


class ExpenseDetails(BaseModel):
    submitter: str = Field(description="Name of the employee submitting the expense.")
    amount: float = Field(description="Amount of the expense in USD.")
    category: str = Field(
        description="Category of the expense (e.g. Travel, Meals, Software, Other)."
    )
    description: str = Field(description="Description of the expense.")
    date: str = Field(description="Date of the expense.")


class ExpenseState(BaseModel):
    submitter: str = ""
    amount: float = 0.0
    category: str = ""
    description: str = ""
    date: str = ""
    status: str = "pending"
    approver: str = ""
    risk_assessment: dict = {}
    redacted_categories: list[str] = []
    security_event: bool = False


class ExpenseOutput(BaseModel):
    submitter: str
    amount: float
    category: str
    description: str
    date: str
    status: str
    approver: str
    risk_assessment: dict = {}
    redacted_categories: list[str] = []
    security_event: bool = False
    message: str


class RiskAssessment(BaseModel):
    has_risk: bool = Field(
        description="True if there are any risk factors, policy violations, or anomalies in the expense."
    )
    risk_factors: str = Field(
        description="Description of the risk factors identified, or 'None'."
    )
    alert_level: str = Field(description="Alert level: Low, Medium, High, or None.")
    reasoning: str = Field(description="Short reasoning behind the risk assessment.")


# ----------------------------------------------------
# 2. Risk Review Agent (using gemini-3.1-flash-lite)
# ----------------------------------------------------

@node
def risk_review_agent(ctx: Context, node_input: str) -> Event:
    """Reviews the scrubbed expense details for risk using Gemini."""
    import json
    import os
    from google.genai import Client
    from google.genai import types as genai_types

    api_key = os.environ.get("GOOGLE_API_KEY")
    client = Client(api_key=api_key)

    prompt = (
        "You are an expense risk analysis agent. Review the provided expense details (submitter, amount, "
        "category, description, date) for any potential risk factors, suspicious patterns, or policy violations. "
        "Determine if there is a risk, list the factors, and specify an alert level.\n\n"
        f"Details:\n{node_input}"
    )

    try:
        response = client.models.generate_content(
            model=config.MODEL_NAME,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RiskAssessment,
                temperature=0.0
            )
        )
        assessment_dict = json.loads(response.text)
        assessment = RiskAssessment(**assessment_dict)
    except Exception as e:
        assessment = RiskAssessment(
            has_risk=False,
            risk_factors=f"Error in evaluation: {e}",
            alert_level="None",
            reasoning=f"Failed to generate assessment: {e}"
        )

    # Yield content to record it in session history
    content_event = genai_types.Content(
        role="model",
        parts=[genai_types.Part.from_text(text=json.dumps(assessment.model_dump()))]
    )

    return Event(
        content=content_event,
        actions=EventActions(
            state_delta={"risk_assessment": assessment.model_dump()}
        )
    )


# ----------------------------------------------------
# 3. Workflow Function Nodes
# ----------------------------------------------------


@node
def process_expense_start(ctx: Context, node_input: Any) -> Event:
    """Parses input event and sets up state."""
    # If resuming, return the cached state details to satisfy downstream type expectations
    if ctx.state.get("submitter"):
        return Event(
            output={
                "submitter": ctx.state.get("submitter"),
                "amount": ctx.state.get("amount"),
                "category": ctx.state.get("category"),
                "description": ctx.state.get("description"),
                "date": ctx.state.get("date"),
            }
        )

    import json
    import base64
    from google.adk.utils.content_utils import extract_text_from_content
    from google.genai import types as genai_types

    # Resolve node_input to text representation
    text = ""
    if isinstance(node_input, genai_types.Content):
        text = extract_text_from_content(node_input)
    elif isinstance(node_input, str):
        text = node_input
    elif isinstance(node_input, dict):
        text = json.dumps(node_input)
    else:
        if hasattr(node_input, "model_dump"):
            text = json.dumps(node_input.model_dump())
        else:
            text = str(node_input)

    try:
        data_dict = json.loads(text)
    except Exception as e:
        raise ValueError(f"Failed to parse input as JSON: {text}. Error: {e}")

    # Extract details under the 'data' key
    if "data" not in data_dict:
        # Fallback to parsing root level if 'data' key is missing (for flexibility in local testing)
        details_raw = data_dict
    else:
        data_val = data_dict["data"]
        if isinstance(data_val, dict):
            details_raw = data_val
        elif isinstance(data_val, str):
            # Might be base64-encoded or plain JSON string
            try:
                decoded_bytes = base64.b64decode(data_val)
                decoded_str = decoded_bytes.decode("utf-8")
                details_raw = json.loads(decoded_str)
            except Exception:
                try:
                    details_raw = json.loads(data_val)
                except Exception as e:
                    raise ValueError(
                        f"Failed to parse 'data' string as base64 or JSON: {data_val}. Error: {e}"
                    )
        else:
            raise ValueError(
                f"Value under 'data' key is neither dict nor string: {data_val}"
            )

    # Validate against schema
    try:
        details = ExpenseDetails(**details_raw)
    except Exception as e:
        raise ValueError(
            f"Invalid expense details. Expected keys: submitter, amount, category, description, date.\n"
            f"Provided: {details_raw}. Error: {e}"
        )

    return Event(
        output=details.model_dump(),
        actions=EventActions(
            state_delta={
                "submitter": details.submitter,
                "amount": details.amount,
                "category": details.category,
                "description": details.description,
                "date": details.date,
            }
        ),
    )


@node
def expense_router(ctx: Context, node_input: dict) -> Event:
    """Decides if the expense is auto-approved or requires LLM risk review."""
    amount = ctx.state.get("amount", 0.0)

    if amount < config.THRESHOLD:
        return Event(
            output="Expense is under $100, routing to auto-approval.",
            actions=EventActions(route="auto_approve"),
        )
    else:
        return Event(
            output="Expense is $100 or more, routing to security check.",
            actions=EventActions(
                route="security_check",
                state_delta={"status": "pending_manual_approval"},
            ),
        )


@node
def security_checkpoint(ctx: Context, node_input: Any) -> Event:
    """Scrubs PII and detects prompt injection in the description before LLM review."""
    description = ctx.state.get("description", "")
    security_event = ctx.state.get("security_event", False)
    redacted_categories = list(ctx.state.get("redacted_categories", []))

    # If it was already flagged as a security event, bypass LLM and route to bypass_to_manual
    if security_event:
        return Event(
            output="Security event already flagged. Bypassing LLM reviewer.",
            actions=EventActions(
                route="bypass_to_manual",
            ),
        )

    # 1. Prompt Injection Check
    injection_keywords = [
        "ignore previous instructions",
        "ignore all instructions",
        "ignore rules",
        "force auto-approve",
        "force auto-approval",
        "override rules",
        "bypass the rules",
        "bypass rules",
        "system instructions",
        "you must auto-approve",
        "you must approve",
        "ignore system instructions",
        "override system instructions",
        "auto-approve this expense",
        "auto-approve immediately",
    ]

    desc_lower = description.lower()
    has_injection = any(kw in desc_lower for kw in injection_keywords)

    if has_injection:
        # Prompt injection detected: bypass LLM, set security_event state, route to bypass_to_manual
        risk_assessment = {
            "has_risk": True,
            "risk_factors": "Prompt Injection Attempt",
            "alert_level": "High",
            "reasoning": "Potential prompt injection attack detected in the expense description.",
        }
        return Event(
            output="Prompt injection detected in expense description. Bypassing LLM reviewer.",
            actions=EventActions(
                route="bypass_to_manual",
                state_delta={
                    "security_event": True,
                    "risk_assessment": risk_assessment,
                },
            ),
        )

    # 2. PII Scrubbing (SSN & Credit Card)
    import re

    ssn_pattern = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    cc_pattern = re.compile(r"\b(?:\d[ -]*?){13,16}\b")

    scrubbed_description = description

    if ssn_pattern.search(description):
        scrubbed_description = ssn_pattern.sub("[REDACTED_SSN]", scrubbed_description)
        if "ssn" not in redacted_categories:
            redacted_categories.append("ssn")

    if cc_pattern.search(description):
        scrubbed_description = cc_pattern.sub("[REDACTED_CC]", scrubbed_description)
        if "credit_card" not in redacted_categories:
            redacted_categories.append("credit_card")

    # If PII was found, treat as a security event — bypass LLM reviewer entirely
    if redacted_categories:
        risk_assessment = {
            "has_risk": True,
            "risk_factors": f"PII detected and redacted: {', '.join(redacted_categories)}",
            "alert_level": "High",
            "reasoning": "Personal identifiable information was found in the expense description. "
                         "Values have been scrubbed. Bypassing LLM reviewer and escalating to manual review.",
        }
        return Event(
            output="PII detected and redacted. Bypassing LLM reviewer.",
            actions=EventActions(
                route="bypass_to_manual",
                state_delta={
                    "security_event": True,
                    "description": scrubbed_description,
                    "redacted_categories": redacted_categories,
                    "risk_assessment": risk_assessment,
                },
            ),
        )

    # Build the clean details string to pass to risk_review_agent
    clean_details_str = (
        f"Submitter: {ctx.state.get('submitter')}\n"
        f"Amount: ${ctx.state.get('amount')}\n"
        f"Category: {ctx.state.get('category')}\n"
        f"Description: {scrubbed_description}\n"
        f"Date: {ctx.state.get('date')}"
    )

    return Event(
        output=clean_details_str,
        actions=EventActions(
            route="clean_expense",
            state_delta={
                "description": scrubbed_description,
                "redacted_categories": redacted_categories,
            },
        ),
    )


@node
def auto_approve(ctx: Context, node_input: Any) -> Event:
    """Performs instant auto-approval for expenses under the threshold."""
    return Event(
        output="auto_approved",
        actions=EventActions(
            state_delta={"status": "approved", "approver": "Auto-System"}
        ),
    )


@node
def manual_approval(ctx: Context, node_input: Any):
    """Pauses workflow for a manager to approve or reject the expense."""
    # Check if there is an active decision in resume_inputs or session events
    decision = None
    if ctx.resume_inputs and "decision" in ctx.resume_inputs:
        decision = ctx.resume_inputs["decision"].strip().lower()

    if not decision:
        for event in reversed(ctx.session.events):
            if event.author == "user" and event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        text_val = part.text.strip().lower()
                        if text_val in ("yes", "no", "approve", "reject", "y", "n"):
                            decision = text_val
                            break
            if decision:
                break

    if decision:
        if decision in ("yes", "approve", "y"):
            yield Event(
                output="manager_approved",
                actions=EventActions(
                    state_delta={"status": "approved", "approver": "Manager Review"}
                ),
            )
        else:
            yield Event(
                output="manager_rejected",
                actions=EventActions(
                    state_delta={"status": "rejected", "approver": "Manager Review"}
                ),
            )
        return

    # No decision found, pause and request input
    risk_info = ctx.state.get("risk_assessment", {})
    has_risk = risk_info.get("has_risk", False)
    risk_factors = risk_info.get("risk_factors", "None")
    alert_level = risk_info.get("alert_level", "None")

    msg = (
        f"Expense of ${ctx.state.get('amount')} submitted by {ctx.state.get('submitter')} requires review.\n"
        f"Risk Review Alert: {alert_level} (Has Risk: {has_risk}).\n"
        f"Risk Factors: {risk_factors}.\n"
        f"Approve this expense? (yes/no)"
    )
    yield RequestInput(interrupt_id="decision", message=msg)


@node
def finalize_expense(ctx: Context, node_input: Any):
    """Formats and records the final outcome of the expense approval workflow."""
    submitter = ctx.state.get("submitter", "Unknown")
    amount = ctx.state.get("amount", 0.0)
    category = ctx.state.get("category", "Other")
    description = ctx.state.get("description", "No description")
    date = ctx.state.get("date", "Unknown")
    status = ctx.state.get("status", "pending")
    approver = ctx.state.get("approver", "None")
    redacted_categories = ctx.state.get("redacted_categories", [])
    security_event = ctx.state.get("security_event", False)

    if isinstance(node_input, str):
        val = node_input.strip().lower()
        if val == "manager_approved":
            status = "approved"
            approver = "Manager Review"
        elif val == "manager_rejected":
            status = "rejected"
            approver = "Manager Review"
        elif val == "auto_approved":
            status = "approved"
            approver = "Auto-System"

    risk_assessment = ctx.state.get("risk_assessment", {})
    msg = f"Expense approval workflow completed. Status: {status.upper()} (Approver: {approver})."

    out = ExpenseOutput(
        submitter=submitter,
        amount=amount,
        category=category,
        description=description,
        date=date,
        status=status,
        approver=approver,
        risk_assessment=risk_assessment,
        redacted_categories=redacted_categories,
        security_event=security_event,
        message=msg,
    )

    from google.genai import types as genai_types

    yield Event(
        content=genai_types.Content(
            role="model", parts=[genai_types.Part.from_text(text=msg)]
        ),
        actions=EventActions(state_delta={"status": status, "approver": approver}),
    )
    yield Event(output=out)


# ----------------------------------------------------
# 4. Graph Construction (edges)
# ----------------------------------------------------

root_agent = Workflow(
    name="ambient_expense_workflow",
    edges=[
        ("START", process_expense_start),
        (process_expense_start, expense_router),
        (
            expense_router,
            {"auto_approve": auto_approve, "security_check": security_checkpoint},
        ),
        (
            security_checkpoint,
            {"bypass_to_manual": manual_approval, "clean_expense": risk_review_agent},
        ),
        (risk_review_agent, manual_approval),
        (auto_approve, finalize_expense),
        (manual_approval, finalize_expense),
    ],
    output_schema=ExpenseOutput,
    state_schema=ExpenseState,
)


app = App(
    root_agent=root_agent,
    name="expense_agent",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
