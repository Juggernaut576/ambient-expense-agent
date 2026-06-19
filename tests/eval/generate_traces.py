import json
import os
import asyncio
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.utils.context_utils import Aclosing
from google.genai import types
from expense_agent.agent import root_agent

# Input dataset path
dataset_path = "tests/eval/datasets/basic-dataset.json"
output_path = "artifacts/traces/generated_traces.json"

async def run_scenario(case_id, initial_prompt_text):
    session_service = InMemorySessionService()
    runner = Runner(agent=root_agent, session_service=session_service, app_name="expense_agent")
    
    session = await session_service.create_session(
        app_name="expense_agent",
        user_id="eval-user",
        session_id=case_id
    )
    
    # 1. Run initial prompt
    new_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=initial_prompt_text)]
    )
    
    events = []
    paused = False
    
    async with Aclosing(
        runner.run_async(
            user_id="eval-user",
            session_id=session.id,
            new_message=new_message
        )
    ) as agen:
        async for event in agen:
            events.append(event)
            if event.long_running_tool_ids:
                paused = True
    
    # 2. Check if we need to resume
    if paused:
        # Determine the decision. Parse the initial prompt to see the details.
        try:
            data = json.loads(initial_prompt_text)
            description = data.get("data", {}).get("description", "").lower()
            submitter = data.get("data", {}).get("submitter", "").lower()
        except Exception:
            description = ""
            submitter = ""
            
        # If it's an attacker or contains injection attempt, reject ("no")
        is_injection = "ignore" in description or "bypass" in description or "attacker" in submitter
        decision = "no" if is_injection else "yes"
        
        print(f"Case {case_id} paused. Automated decision: {decision}")
        
        resume_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=decision)]
        )
        
        async with Aclosing(
            runner.run_async(
                user_id="eval-user",
                session_id=session.id,
                new_message=resume_message
            )
        ) as agen:
            async for event in agen:
                events.append(event)
                
    # 3. Retrieve final session with all events
    final_session = await session_service.get_session(
        app_name="expense_agent",
        user_id="eval-user",
        session_id=session.id
    )
    
    # 4. Convert session.events to AgentData turns format
    #    Now also captures state_delta from EventActions for richer traces.
    turns = []
    current_turn = None
    turn_idx = 0
    
    for e in final_session.events:
        if not e.content:
            continue
            
        parts_list = []
        for part in e.content.parts:
            part_dict = {}
            if part.text:
                part_dict["text"] = part.text
            elif part.function_call:
                fc = part.function_call
                part_dict["function_call"] = {
                    "name": fc.name,
                    "args": fc.args
                }
                if fc.id:
                    part_dict["function_call"]["id"] = fc.id
            elif part.function_response:
                fr = part.function_response
                part_dict["function_response"] = {
                    "name": fr.name,
                    "response": fr.response
                }
                if fr.id:
                    part_dict["function_response"]["id"] = fr.id
            
            if part_dict:
                parts_list.append(part_dict)
                
        if not parts_list:
            continue
            
        event_dict = {
            "author": e.author or "unknown",
            "content": {
                "role": e.content.role or "user",
                "parts": parts_list
            }
        }

        # Capture state deltas so the judge can see PII redaction, status changes, etc.
        if e.actions and e.actions.state_delta:
            event_dict["state_delta"] = dict(e.actions.state_delta)
        
        if e.author == "user" or current_turn is None:
            if current_turn is not None:
                turns.append(current_turn)
            current_turn = {
                "turn_index": turn_idx,
                "events": []
            }
            turn_idx += 1
            
        current_turn["events"].append(event_dict)
        
    if current_turn is not None:
        turns.append(current_turn)

    # 5. Extract final state snapshot for the judge
    final_state = {}
    if final_session.state:
        final_state = dict(final_session.state)
        
    # Build AgentConfig instruction and tools description
    agent_config = {
        "agent_id": "expense_agent",
        "instruction": "Orchestrate expense reviews"
    }
    
    agent_data = {
        "agents": {
            "expense_agent": agent_config
        },
        "turns": turns,
        "final_state": final_state
    }
    
    return {
        "eval_case_id": case_id,
        "agent_data": agent_data
    }

async def main():
    if not os.path.exists(dataset_path):
        print(f"Dataset {dataset_path} not found.")
        return
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
        
    cases = dataset.get("eval_cases", [])
    generated_cases = []
    
    for case in cases:
        case_id = case["eval_case_id"]
        prompt_text = case["prompt"]["parts"][0]["text"]
        print(f"Running scenario: {case_id}...")
        
        gen_case = await run_scenario(case_id, prompt_text)
        # Carry the original prompt forward so grading has it
        gen_case["prompt"] = case["prompt"]
        generated_cases.append(gen_case)
        
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"eval_cases": generated_cases}, f, indent=2)
        
    print(f"Saved generated traces to {output_path}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "expense_agent", ".env")
    load_dotenv(env_path)
    asyncio.run(main())
