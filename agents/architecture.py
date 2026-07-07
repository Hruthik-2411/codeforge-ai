# agents/architecture.py

"""
Architecture Agent — fourth agent in the pipeline.

Responsibility:
  Read the project idea AND the validated requirements.
  Design the system architecture: style, components, tech stack,
  scalability approach, security measures.

Why the Architecture agent is the hardest prompt to write:
  It must consume Requirements output and produce decisions that are
  CONSISTENT with those requirements. The LLM tends to produce
  generic architectures unless the requirements — especially NFRs —
  are explicitly referenced in the prompt.

  We format requirements into the prompt as a structured list so
  the LLM can see exactly what constraints it's designing for.

What a good architecture output contains:
  - A justified style choice (monolith/microservices/etc)
    with reasoning tied to specific NFRs
  - Named components with technologies and communication patterns
  - A complete tech stack by layer (not just "React + Node")
  - Scalability notes that explain HOW the system scales
  - Security that goes beyond "use HTTPS"
"""

import json
from schemas.pipeline_state import PipelineState
from schemas.artifacts import Architecture, ArchitectureStyle
from agents.base_agent import BaseAgent


class ArchitectureAgent(BaseAgent):

    def __init__(self):
        super().__init__(agent_name="architecture")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:
        """
        Build the architecture design prompt.

        Inputs read from state:
          - project_idea: the raw user input
          - requirements: validated Requirements from RequirementAgent

        The key technique here: format the Requirements output
        into the prompt as explicit sections. The LLM must
        reference them in its architecture decisions.

        If requirements is None (RequirementAgent failed/skipped),
        we fall back to using just the project idea.
        This makes the Architecture agent resilient to upstream failure.
        """
        project_idea = state["project_idea"]

        # ── Format requirements into prompt ────────────────────
        requirements_section = ""
        req = state.get("requirements")

        if req:
            # Format each requirement type as a numbered/bulleted list
            # so the LLM can reference specific items in its decisions

            functional_str = "\n".join(
                f"  {i+1}. {r}"
                for i, r in enumerate(req.functional)
            )
            nfr_str = "\n".join(
                f"  - {r}"
                for r in req.non_functional
            )
            constraints_str = "\n".join(
                f"  - {r}"
                for r in req.constraints
            )
            priority_str = "\n".join(
                f"  - {r}"
                for r in req.priority_features
            )

            requirements_section = f"""
REQUIREMENTS (validated by Requirement Agent — your architecture MUST satisfy these):

Functional Requirements:
{functional_str}

Non-Functional Requirements (these directly drive architecture decisions):
{nfr_str}

Constraints (hard limits — you cannot violate these):
{constraints_str}

Priority MVP Features (the core system must support these first):
{priority_str}
"""
        else:
            # Fallback if Requirement agent failed
            requirements_section = f"""
NOTE: Requirement analysis was not available.
Design architecture based on the project idea alone.
"""

        # ── RAG context slot ───────────────────────────────────
        rag_section = ""
        if rag_context:
            rag_section = f"""
REFERENCE KNOWLEDGE (use this to inform technology and pattern decisions):
{rag_context}
"""

        # ── Architecture style guidance ────────────────────────
        # Include guidance on when to choose each style so the LLM
        # makes a justified decision, not a random one
        style_guidance = """
ARCHITECTURE STYLE GUIDE (choose the most appropriate):
  - monolithic:     Simple projects, small teams, rapid MVP. Single deployable unit.
  - microservices:  Complex domains, large teams, high scalability needs. Multiple services.
  - serverless:     Event-driven workloads, variable traffic, minimal ops overhead.
  - event_driven:   High decoupling needed, async processing, message queues central.
  - layered:        Enterprise apps, clear separation of presentation/business/data layers.

Choose based on the NON-FUNCTIONAL REQUIREMENTS above.
High concurrent users → microservices or layered with horizontal scaling.
Simple CRUD app → monolithic or layered.
"""

        # ── Schema ────────────────────────────────────────────
        schema_str = json.dumps(Architecture.model_json_schema(), indent=2)

        # ── Valid enum values for ArchitectureStyle ───────────
        valid_styles = [s.value for s in ArchitectureStyle]

        prompt = f"""You are a senior software architect with 15 years of experience
designing scalable, production-grade systems.

PROJECT IDEA:
{project_idea}
{requirements_section}{rag_section}{style_guidance}

YOUR TASK:
Design a complete system architecture for this project.
Your decisions MUST be justified by the requirements above.
Do not make generic recommendations — every choice must reference
a specific requirement or constraint that drives it.

COMPONENT DESIGN RULES:
- Name each component specifically (not "Backend Service" but "Order Management Service")
- For each component: state its technology, its single responsibility, and what it talks to
- communicates_with must list actual component names you define (not vague terms)

TECH STACK RULES:
- Be specific: not "JavaScript framework" but "React 18 with TypeScript"
- Cover all layers: frontend, backend, database, cache, queue, auth, deployment
- Every technology choice must be justifiable from the requirements

SCALABILITY RULES:
- Explain HOW the system scales — horizontal pods, read replicas, CDN, etc.
- Reference the specific NFR that drives the scalability approach

SECURITY RULES:
- Cover authentication mechanism with specifics (JWT expiry, refresh tokens, etc.)
- Cover data protection (encryption at rest/transit, PII handling)
- Cover API security (rate limiting, input validation, CORS)

OUTPUT SCHEMA:
{schema_str}

RULES:
- style must be exactly one of: {valid_styles}
- components: minimum 4 named components
- tech_stack: must have keys for at least: frontend, backend, database, auth
- security_considerations: minimum 3 specific items
- Return ONLY valid JSON matching the schema, no text before or after

Design the architecture now:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=Architecture,
        )

    def _get_state_update(self, validated_output: Architecture) -> dict:
        return {"architecture": validated_output}