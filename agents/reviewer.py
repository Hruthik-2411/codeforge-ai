# agents/reviewer.py

"""
Reviewer Agent — final agent in the pipeline.

Responsibility:
  Read ALL previous agent outputs.
  Cross-validate them for consistency and completeness.
  Produce a structured quality report.

What the Reviewer checks:
  1. API ↔ Database consistency
     Every entity in API endpoints must exist in the database schema.
     Every field in API responses must exist as a database column.

  2. Architecture ↔ Requirements consistency
     Do the NFRs match the architecture choices?
     If NFR says "10k concurrent users" and architecture is monolith
     with no scaling strategy — that's a critical finding.

  3. Requirements completeness
     Does the API cover all functional requirements?
     Is every priority feature addressable with the current design?

  4. Database ↔ Requirements consistency
     Does the schema have tables for every entity implied by requirements?
     Are the right columns indexed for performance NFRs?

Why consistency_score matters:
  This float (0.0–1.0) is the primary quality metric for the
  load testing layer. At concurrency=1, we expect high scores.
  At concurrency=50, if prompts degrade due to context pressure
  or the LLM rushes, scores drop. That quality vs concurrency
  curve is a real finding about the system's behaviour under load.
"""

import json
from schemas.pipeline_state import PipelineState
from schemas.artifacts import ReviewReport
from agents.base_agent import BaseAgent


class ReviewerAgent(BaseAgent):

    def __init__(self):
        super().__init__(agent_name="reviewer")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:

        project_idea = state["project_idea"]

        # ── Format all previous outputs as summaries ───────────
        # We don't dump full JSON — too many tokens, buries signal.
        # We extract the signal the Reviewer needs for cross-validation.

        # Requirements summary
        req_summary = "Requirements: NOT AVAILABLE"
        req = state.get("requirements")
        if req:
            req_summary = f"""
REQUIREMENTS SUMMARY:
  Functional ({len(req.functional)} items):
{chr(10).join(f'    - {r}' for r in req.functional)}

  Non-Functional ({len(req.non_functional)} items):
{chr(10).join(f'    - {r}' for r in req.non_functional)}

  Constraints:
{chr(10).join(f'    - {r}' for r in req.constraints)}

  Priority Features: {', '.join(req.priority_features)}
"""

        # Architecture summary
        arch_summary = "Architecture: NOT AVAILABLE"
        arch = state.get("architecture")
        if arch:
            components_str = "\n".join(
                f"    - {c.name} ({c.technology}): {c.responsibility}"
                for c in arch.components
            )
            arch_summary = f"""
ARCHITECTURE SUMMARY:
  Style: {arch.style}
  Rationale: {arch.rationale}
  Components:
{components_str}
  Tech stack: {json.dumps(arch.tech_stack)}
  Scalability: {arch.scalability_notes}
  Security: {'; '.join(arch.security_considerations)}
"""

        # Database summary
        db_summary = "Database Schema: NOT AVAILABLE"
        db = state.get("db_schema")
        if db:
            tables_str = "\n".join(
                f"    - {t.name} ({len(t.columns)} columns): "
                f"{', '.join(c.name for c in t.columns[:5])}"
                f"{'...' if len(t.columns) > 5 else ''}"
                for t in db.tables
            )
            db_summary = f"""
DATABASE SUMMARY:
  Technology: {db.database_type}
  Tables ({len(db.tables)}):
{tables_str}
  Relationships:
{chr(10).join(f'    - {r}' for r in db.relationships)}
"""

        # API summary
        api_summary = "API Design: NOT AVAILABLE"
        api = state.get("api_design")
        if api:
            endpoints_str = "\n".join(
                f"    - {e.method.value} {e.path} "
                f"[auth={'yes' if e.auth_required else 'no'}]"
                for e in api.endpoints
            )
            api_summary = f"""
API DESIGN SUMMARY:
  Base URL: {api.base_url}
  Authentication: {api.authentication}
  Rate limiting: {api.rate_limiting}
  Endpoints ({len(api.endpoints)}):
{endpoints_str}
"""

        # Execution plan summary
        plan_summary = ""
        plan = state.get("execution_plan")
        if plan:
            plan_summary = f"""
EXECUTION PLAN:
  Complexity: {plan.estimated_complexity}
  Project summary: {plan.project_summary[:200]}
"""

        schema_str = json.dumps(ReviewReport.model_json_schema(), indent=2)

        prompt = f"""You are a principal software engineer conducting a thorough
technical review of a software project blueprint.

PROJECT:
{project_idea}

You are reviewing the complete set of engineering artifacts generated for this project.
Your job is to find real problems — inconsistencies, gaps, contradictions — not
to praise the work. Be specific and critical.
{plan_summary}
{req_summary}
{arch_summary}
{db_summary}
{api_summary}

YOUR TASK:
Cross-validate all artifacts against each other and against the project requirements.

WHAT TO CHECK — go through each systematically:

1. API ↔ DATABASE CONSISTENCY:
   - Does every entity in API endpoints have a corresponding database table?
   - Do API response field names match actual database column names?
   - Does the API cover CRUD operations for every major database table?

2. ARCHITECTURE ↔ REQUIREMENTS CONSISTENCY:
   - Does the architecture style match the scalability NFRs?
   - Does the tech stack satisfy all stated constraints?
   - Are all priority features supported by the architecture?

3. DATABASE ↔ REQUIREMENTS CONSISTENCY:
   - Does the schema have a table for every entity implied by functional requirements?
   - Are performance-critical columns indexed (as implied by NFRs)?
   - Are required relationships captured in foreign keys?

4. API ↔ REQUIREMENTS CONSISTENCY:
   - Does the API have endpoints for every functional requirement?
   - Is authentication properly required on protected endpoints?
   - Are all priority MVP features implementable with these endpoints?

5. COMPLETENESS CHECK:
   - Are there any obvious missing components?
   - Are there security vulnerabilities in the design?
   - Are there scalability bottlenecks given the NFRs?

SEVERITY LEVELS:
  critical:   Will definitely cause failure. Must be fixed before implementation.
              Example: API references table 'deliveries' but no such table exists in schema.
  warning:    Likely to cause problems. Should be fixed.
              Example: No index on orders.user_id but queries will filter by user frequently.
  suggestion: Improvement opportunity, not blocking.
              Example: Consider adding soft delete to orders table.

CONSISTENCY SCORE GUIDE (0.0 to 1.0):
  0.9–1.0:  All artifacts consistent, minor suggestions only
  0.7–0.89: Generally consistent, some warnings, no criticals
  0.5–0.69: Several warnings or 1-2 criticals, needs revision
  0.0–0.49: Multiple criticals, significant rework needed

OUTPUT SCHEMA:
{schema_str}

RULES:
- Return ONLY valid JSON matching the schema
- findings: list every issue found. Empty list only if truly nothing is wrong.
- critical_issues_count: count of findings with severity="critical"
- approved_for_implementation: true ONLY if critical_issues_count is 0
- consistency_score: honest decimal between 0.0 and 1.0
- overall_quality: must be one of: excellent, good, needs_revision, poor
- summary: 2-3 sentences summarising the overall state of the blueprint

Review all artifacts now and return the review report JSON:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=ReviewReport,
        )

    def _get_state_update(self, validated_output: ReviewReport) -> dict:
        return {"review_report": validated_output}