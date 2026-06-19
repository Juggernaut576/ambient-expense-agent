import os
import subprocess
import sys
from dotenv import load_dotenv

def main():
    # Load .env file
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "expense_agent", ".env")
    load_dotenv(env_path)
    
    # Run agents-cli eval grade
    cmd = [
        "uv", "run", "python", "tests/eval/grade_locally.py"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, shell=True)
    sys.exit(result.returncode)

if __name__ == "__main__":
    main()
