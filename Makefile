install:
	uv sync --dev --extra lint

playground:
	uv run agents-cli playground

generate-traces:
	uv run python tests/eval/generate_traces.py

grade:
	uv run python tests/eval/run_grade.py
