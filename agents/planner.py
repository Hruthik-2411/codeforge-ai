# agents/planner.py

"""
Planner Agent — the first agent to run in the pipeline.

Responsibility:
  Read the project idea from state and produce an ExecutionPlan
  that lists all tasks, which agent handles each, and what
  depends on what.

Why Planner runs first:
  The Supervisor needs to know the execution roadmap before
  dispatching other agents. The Planner's output (ExecutionPlan)
  is what the Supervisor reads to confirm the pipeline is
  structured correctly.

  In future versions, the Supervisor can use the ExecutionPlan
  to dynamically skip agents or change ordering. Right now the
  graph is static, but the Planner's output gives us that
  extensibility hook.
"""

from schemas.pipeline_state import PipelineState
from schemas.artifacts import ExecutionPlan
from agents.base_agent import BaseAgent


class PlannerAgent(BaseAgent):
    """
    Inherits from BaseAgent.

    What PlannerAgent implements (the two required abstract methods):
      _build_prompt  → constructs the full LLM prompt for this agent
      _run_agent     → calls _call_llm_with_retry with ExecutionPlan schema
      _get_state_update → maps output to the correct state key

    What PlannerAgent inherits (doesn't need to implement):
      _get_system_prompt  → shared system prompt for all agents
      _extract_json       → handles all LLM response formats
      _call_llm_with_retry → retry logic with error feedback
      run                 → LangGraph entry point, metrics, error handling
    """

    def __init__(self):
        # Pass agent name to base class.
        # This name appears in logs and in agent_metrics.
        super().__init__(agent_name="planner")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:
        """
        Build the complete prompt for the Planner agent.

        The prompt has four sections:
        1. Context — what the user wants to build
        2. Your task — what the Planner must do
        3. Agent descriptions — so the LLM knows what each agent does
           and can write meaningful task descriptions
        4. Output schema — the exact JSON structure required

        Why include agent descriptions in the Planner prompt?
        Without them, the LLM writes generic task descriptions like
        "Task 1: do requirement analysis". With them, it writes
        "Extract functional and non-functional requirements including
        user auth flows, data storage needs, and API integration points"
        — which is actually useful context for the Requirement agent.
        """

        # Pull the project idea from shared state
        project_idea = state["project_idea"]

        # Get the JSON schema for ExecutionPlan as a string.
        # This tells the LLM exactly what fields to produce.
        schema = ExecutionPlan.model_json_schema()

        # Build the schema as a clean JSON string for the prompt
        import json
        schema_str = json.dumps(schema, indent=2)

        prompt = f"""You are analyzing a software project idea to create a detailed execution plan.

PROJECT IDEA:
{project_idea}

YOUR TASK:
Create a structured execution plan for building this software project.
Break the project into tasks, assign each to the appropriate agent, and define dependencies.

AVAILABLE AGENTS AND WHAT THEY DO:
- requirement: Extracts functional requirements, non-functional requirements, constraints, and ambiguities from the project idea
- architecture: Designs the system architecture, selects technology stack, defines components and their interactions
- database: Designs the database schema, defines tables, columns, relationships, and indexing strategy
- api_design: Designs the REST API endpoints, request/response schemas, authentication, and rate limiting
- reviewer: Reviews all generated artifacts for consistency, completeness, and correctness

TASK ORDERING RULES:
- requirement must run before architecture (architecture depends on knowing requirements)
- architecture must run before database and api_design (schema depends on architectural decisions)
- database and api_design can run after architecture (they are independent of each other)
- reviewer must run last (it reviews all other outputs)

OUTPUT SCHEMA YOU MUST FOLLOW EXACTLY:
{schema_str}

IMPORTANT RULES:
- Return ONLY valid JSON matching the schema above
- No text before or after the JSON
- task_id format: "task_001", "task_002", etc.
- agent field must be exactly one of: requirement, architecture, database, api_design, reviewer
- depends_on must list task_ids that must complete before this task
- estimated_complexity must be exactly: low, medium, or high

Now analyze the project idea and return the execution plan JSON:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        """
        Calls the base class LLM retry loop with ExecutionPlan
        as the output schema.

        _call_llm_with_retry will:
        1. Call Groq with the prompt
        2. Extract JSON from the response
        3. Validate against ExecutionPlan schema
        4. Retry with error feedback if validation fails
        5. Return (validated_ExecutionPlan, metrics_dict)
        """
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=ExecutionPlan,
        )

    def _get_state_update(self, validated_output: ExecutionPlan) -> dict:
        """
        Maps the validated ExecutionPlan to the correct state key.

        LangGraph merges this dict into the pipeline state.
        After this runs, state["execution_plan"] holds the
        validated ExecutionPlan object.
        """
        return {"execution_plan": validated_output}