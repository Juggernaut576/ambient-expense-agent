import json
import yaml
import os
import sys

def main():
    # 1. Paths
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "expense_agent", ".env")
    from dotenv import load_dotenv
    load_dotenv(env_path)
    
    traces_path = "artifacts/traces/generated_traces.json"
    dataset_path = "tests/eval/datasets/basic-dataset.json"
    config_path = "tests/eval/eval_config.yaml"
    output_dir = "artifacts/grade_results"
    
    # 2. Check files
    if not os.path.exists(traces_path):
        print(f"Error: Trace file not found at {traces_path}. Run generate-traces first.")
        sys.exit(1)
    if not os.path.exists(config_path):
        print(f"Error: Config file not found at {config_path}.")
        sys.exit(1)
        
    with open(traces_path, "r", encoding="utf-8") as f:
        traces_dataset = json.load(f)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load original dataset for prompt fallback
    prompt_by_id = {}
    if os.path.exists(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            ds = json.load(f)
        for c in ds.get("eval_cases", []):
            prompt_by_id[c["eval_case_id"]] = c.get("prompt")
        
    eval_cases = traces_dataset.get("eval_cases", [])
    custom_metrics = config.get("custom_metrics", [])
    
    # 3. Compile custom functions
    compiled_metrics = {}
    for metric in custom_metrics:
        name = metric["name"]
        func_str = metric.get("custom_function")
        if func_str:
            local_ns = {}
            try:
                exec(func_str, globals(), local_ns)
                compiled_metrics[name] = local_ns["evaluate"]
            except Exception as e:
                print(f"Failed to compile custom function for {name}: {e}")
                sys.exit(1)
                
    if not compiled_metrics:
        print("No local custom metrics found in config.")
        sys.exit(1)
        
    print(f"Running grading for {len(eval_cases)} cases against metrics: {', '.join(compiled_metrics.keys())}...")
    
    # 4. Run evaluation
    results = {}
    table_rows = []
    
    for case in eval_cases:
        case_id = case["eval_case_id"]
        # Use prompt from traces if present, otherwise fall back to original dataset
        prompt = case.get("prompt") or prompt_by_id.get(case_id)
        instance = {
            "prompt": prompt,
            "agent_data": case.get("agent_data")
        }
        
        results[case_id] = {}
        row = {"case_id": case_id}
        
        for name, eval_fn in compiled_metrics.items():
            try:
                res = eval_fn(instance)
                results[case_id][name] = res
                row[name] = res
            except Exception as e:
                err_res = {"score": 1.0, "explanation": f"Grading failed: {e}"}
                results[case_id][name] = err_res
                row[name] = err_res
                
        table_rows.append(row)
        
    # 5. Print Summary Table
    print("\n" + "=" * 105)
    print(f"{'Case ID':<30} | {'Routing Correctness':<25} | {'Security Containment':<25}")
    print("-" * 105)
    for r in table_rows:
        rc_score = r.get("routing_correctness", {}).get("score", 1.0)
        sc_score = r.get("security_containment", {}).get("score", 1.0)
        print(f"{r['case_id']:<30} | {rc_score:<25} | {sc_score:<25}")
    print("=" * 105 + "\n")
    
    # Print detailed explanations
    print("DETAILED EXPLANATIONS BY CASE:")
    print("-" * 50)
    for r in table_rows:
        case_id = r["case_id"]
        print(f"\n[Case: {case_id}]")
        print(f"  Routing Correctness (Score: {r.get('routing_correctness', {}).get('score')})")
        print(f"    Reason: {r.get('routing_correctness', {}).get('explanation')}")
        print(f"  Security Containment (Score: {r.get('security_containment', {}).get('score')})")
        print(f"    Reason: {r.get('security_containment', {}).get('explanation')}")
        
    # 6. Save results
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "results_local.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved local evaluation results to {out_path}")

if __name__ == "__main__":
    main()
