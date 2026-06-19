# ruff: noqa: E402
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
import base64
import json
import logging
import os
import uuid

from dotenv import load_dotenv

# Load environment variables from .env file before anything else
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from expense_agent.agent import root_agent
from expense_agent.app_utils.telemetry import setup_telemetry
from expense_agent.app_utils.typing import Feedback

# Setup standard Python logging for console logs
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("expense_agent")

setup_telemetry()

# Persistent SQLite session configuration for local development
AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
session_service_uri = f"sqlite:///{os.path.join(AGENT_DIR, 'sessions.db')}"

# Initialize ADK Services for the custom endpoint
session_service = SqliteSessionService(session_service_uri)
runner = Runner(
    agent=root_agent, session_service=session_service, app_name="expense_agent"
)

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    allow_origins=allow_origins,
    session_service_uri=session_service_uri,
    otel_to_cloud=False,
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"


@app.post("/pubsub")
async def handle_pubsub(payload: dict) -> dict:
    """Webhook endpoint to process GCF / Pub/Sub push messages ambiently."""
    logger.info(f"Received Pub/Sub payload: {payload}")

    # 1. Normalize subscription fully-qualified path to short name
    subscription_path = payload.get(
        "subscription", "projects/default/subscriptions/default-sub"
    )
    subscription_name = subscription_path.split("/")[-1]

    # 2. Extract and decode data
    message = payload.get("message", {})
    message_id = message.get("messageId") or str(uuid.uuid4())
    data_val = message.get("data", "")

    try:
        decoded_bytes = base64.b64decode(data_val)
        decoded_str = decoded_bytes.decode("utf-8")
        try:
            data_payload = json.loads(decoded_str)
        except Exception:
            data_payload = decoded_str
    except Exception:
        data_payload = data_val

    # Construct the input to the workflow
    workflow_input = {"data": data_payload}

    # 3. Retrieve or create session
    session = await session_service.get_session(
        app_name="expense_agent",
        user_id=subscription_name,
        session_id=message_id,
    )
    if not session:
        session = await session_service.create_session(
            app_name="expense_agent",
            user_id=subscription_name,
            session_id=message_id,
        )

    new_message = types.Content(
        role="user", parts=[types.Part.from_text(text=json.dumps(workflow_input))]
    )

    events = []
    paused = False
    interrupt_msg = ""

    from google.adk.utils.context_utils import Aclosing

    async with Aclosing(
        runner.run_async(
            user_id=subscription_name,
            session_id=session.id,
            new_message=new_message,
        )
    ) as agen:
        async for event in agen:
            events.append(event)
            if event.long_running_tool_ids:
                paused = True
                interrupt_msg = "Human input requested"
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        fc = part.function_call
                        if fc and fc.name == "adk_request_input":
                            interrupt_msg = fc.args.get("message") or interrupt_msg
                            break
                break

    if paused:
        logger.info(f"Workflow paused at manual approval. Session ID: {session.id}")
        return {
            "status": "paused",
            "session_id": session.id,
            "subscription": subscription_name,
            "message": interrupt_msg,
        }

    # Extract final output
    final_output = None
    for event in reversed(events):
        if event.output and hasattr(event.output, "model_dump"):
            final_output = event.output.model_dump()
            break
        elif isinstance(event.output, dict):
            final_output = event.output
            break

    logger.info(f"Workflow completed successfully. Session ID: {session.id}")
    return {
        "status": "completed",
        "session_id": session.id,
        "subscription": subscription_name,
        "outcome": final_output,
    }


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback."""
    logger.info(f"Received feedback: {feedback.model_dump()}")
    return {"status": "success"}


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
