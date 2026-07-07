# test_day2.py
# Run with: python test_day2.py

print("Testing Day 2 setup...\n")

# ── Test 1: Imports ────────────────────────────────────────────
print("1. Testing imports...")
from agents.planner import PlannerAgent
from agents.supervisor import build_pipeline_graph, supervisor_node
from schemas.pipeline_state import PipelineState
print("   All Day 2 imports successful.")

# ── Test 2: PlannerAgent instantiation ────────────────────────
print("\n2. Testing PlannerAgent instantiation...")
planner = PlannerAgent()
print(f"   PlannerAgent created. Name: {planner.agent_name}")

# ── Test 3: Prompt building ────────────────────────────────────
print("\n3. Testing prompt building...")
sample_state: PipelineState = {
    "project_idea": "Build a task management app",
    "execution_plan": None,
    "requirements": None,
    "architecture": None,
    "db_schema": None,
    "api_design": None,
    "review_report": None,
    "completed_agents": [],
    "errors": [],
    "agent_metrics": [],
}

prompt = planner._build_prompt(sample_state)
print(f"   Prompt built. Length: {len(prompt)} characters")
print(f"   Contains project idea: {'task management' in prompt}")
print(f"   Contains schema: {'ExecutionPlan' in prompt or 'project_summary' in prompt}")

# ── Test 4: Supervisor node ────────────────────────────────────
print("\n4. Testing supervisor node...")
result = supervisor_node(sample_state)
print(f"   Supervisor returned keys: {list(result.keys())}")
print(f"   completed_agents initialised: {result['completed_agents']}")
print(f"   errors initialised: {result['errors']}")

# ── Test 5: Graph compilation ──────────────────────────────────
print("\n5. Testing graph compilation...")
graph = build_pipeline_graph()
print(f"   Graph compiled successfully: {type(graph).__name__}")

# ── Test 6: JSON extraction ────────────────────────────────────
print("\n6. Testing JSON extraction (base agent)...")
from agents.base_agent import BaseAgent

# We can't instantiate BaseAgent directly (it's abstract)
# but we can test the _extract_json method via PlannerAgent
# since PlannerAgent inherits it.

test_cases = [
    ('Pure JSON', '{"functional": ["test"]}'),
    ('With fence', '```json\n{"functional": ["test"]}\n```'),
    ('With preamble', 'Here is the output:\n{"functional": ["test"]}'),
]

for case_name, test_input in test_cases:
    try:
        extracted = planner._extract_json(test_input)
        import json
        parsed = json.loads(extracted)
        print(f"   {case_name}: OK — extracted {len(extracted)} chars")
    except Exception as e:
        print(f"   {case_name}: FAILED — {e}")

print("\nDay 2 tests complete.")
print("Run 'python pipeline.py' to execute the full pipeline with a real Groq call.")