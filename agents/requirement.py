# agents/requirement.py

"""
Requirement Agent — second agent in the pipeline after Planner.

Responsibility:
  Read the project idea and the execution plan.
  Extract structured requirements: functional, non-functional,
  constraints, ambiguities, and priority features.

Why requirements come before everything else:
  Every other agent's decisions flow from requirements.
  The Architecture agent asks: "what NFRs constrain the design?"
  The Database agent asks: "what entities does the system manage?"
  The API agent asks: "what operations must the API support?"

  If requirements are vague or wrong, every downstream artifact
  is built on a broken foundation. The Requirement agent is the
  most important agent for output quality.

What makes a good requirement agent prompt:
  1. Ask for specific, testable requirements — not "should be fast"
     but "response time under 200ms for search queries"
  2. Force separation of functional vs non-functional vs constraints
     so downstream agents can filter what's relevant to them
  3. Ask it to surface ambiguities — things the project idea didn't
     specify. This is what separates a thoughtful analysis from
     a surface-level summary.
"""

import json
from schemas.pipeline_state import PipelineState
from schemas.artifacts import Requirements
from agents.base_agent import BaseAgent


class RequirementAgent(BaseAgent):

    def __init__(self):
        super().__init__(agent_name="requirement")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:
        """
        Build the requirement extraction prompt.

        Inputs read from state:
          - project_idea: the raw user input
          - execution_plan: the Planner's output (for context)

        The prompt is structured in sections so the LLM
        processes each type of requirement separately.
        Mixing them in one ask leads to NFRs slipping into
        functional requirements and vice versa.
        """
        project_idea = state["project_idea"]

        # Include execution plan context if available
        # This tells the LLM what the system's scope was determined to be
        plan_context = ""
        if state.get("execution_plan"):
            plan = state["execution_plan"]
            plan_context = f"""
PROJECT SCOPE (determined by planning phase):
  Summary: {plan.project_summary}
  Complexity: {plan.estimated_complexity}
  Planned tasks: {len(plan.tasks)} engineering tasks
"""

        # RAG context slot — empty until Day 5
        rag_section = ""
        if rag_context:
            rag_section = f"""
REFERENCE KNOWLEDGE (use this to inform your analysis):
{rag_context}
"""

        # Get the JSON schema to embed in the prompt
        schema_str = json.dumps(Requirements.model_json_schema(), indent=2)

        prompt = f"""You are a senior software requirements analyst.
Analyze the following project idea and extract comprehensive, structured requirements.
{plan_context}{rag_section}
PROJECT IDEA:
{project_idea}

YOUR TASK:
Extract all requirements from this project idea. Be thorough and specific.
Do not make up requirements that aren't implied by the project — but DO infer
reasonable requirements from context (e.g. a food delivery app implies user auth,
payment processing, order tracking even if not explicitly stated).

REQUIREMENT CATEGORIES — extract each separately:

FUNCTIONAL REQUIREMENTS:
  What the system must DO. User-facing features and system behaviours.
  Format: "Users can [action]" or "The system must [behaviour]"
  Examples:
    - "Users can register and log in with email and password"
    - "Restaurant owners can add, edit, and remove menu items"
    - "The system must send order confirmation emails"

NON-FUNCTIONAL REQUIREMENTS:
  How well the system performs — quality attributes.
  Must be SPECIFIC and MEASURABLE, not vague.
  Examples (good):  "API response time under 200ms for 95th percentile"
  Examples (bad):   "The system should be fast" ← too vague, reject this
  Cover: performance, scalability, availability, security, reliability

CONSTRAINTS:
  Technical or business limits that restrict solution choices.
  Examples:
    - "Must integrate with Stripe for payment processing"
    - "Must support iOS and Android mobile platforms"
    - "System must comply with GDPR for EU users"

AMBIGUITIES:
  Things the project idea didn't specify that need answers before implementation.
  Think like an architect who needs to make decisions — what information is missing?
  Examples:
    - "Is real-time order tracking via WebSocket or polling?"
    - "What is the expected number of concurrent users at peak?"
    - "Should restaurant owners have a web dashboard or mobile app?"

PRIORITY FEATURES (MVP):
  The 3-5 core features without which the product doesn't work at all.
  These are what you'd build first in a 2-week sprint.

OUTPUT SCHEMA YOU MUST FOLLOW EXACTLY:
{schema_str}

RULES:
- Return ONLY valid JSON matching the schema
- functional: minimum 5 items, each starting with "Users can" or "The system must"
- non_functional: minimum 3 items, each with a specific measurable target
- constraints: minimum 2 items
- priority_features: exactly 3-5 items
- No text before or after the JSON

Analyze the project and return the requirements JSON now:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=Requirements,
        )

    def _get_state_update(self, validated_output: Requirements) -> dict:
        return {"requirements": validated_output}