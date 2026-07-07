# schemas/pipeline_state.py

"""
The shared state that flows through the LangGraph pipeline.

This is the single source of truth during a pipeline run.
Every agent reads from it and writes back to it.

Think of it as a baton in a relay race — each agent
adds to it and passes it forward. The Reviewer at the
end reads everything all previous agents wrote.
"""

from typing import TypedDict, Optional
from schemas.artifacts import (
    ExecutionPlan,
    Requirements,
    Architecture,
    DatabaseSchema,
    APIDesign,
    ReviewReport,
)


class PipelineState(TypedDict):
    """
    TypedDict — why not dataclass or Pydantic model?

    LangGraph requires TypedDict specifically because it uses
    Python's type annotation system to introspect the state keys
    at graph construction time. It builds an internal schema
    of the state and validates transitions against it.

    Optional[X] means the field starts as None and gets populated
    as agents complete. This is intentional — the initial state
    only has project_idea set.
    """

    # ── Input ─────────────────────────────────────────────────────
    project_idea: str
    # The raw text the user types: "Build a food delivery app"

    # ── Per-agent outputs ──────────────────────────────────────────
    # Each field maps to one agent's Pydantic artifact.
    # None = that agent hasn't run yet.
    execution_plan: Optional[ExecutionPlan]
    requirements: Optional[Requirements]
    architecture: Optional[Architecture]
    db_schema: Optional[DatabaseSchema]
    api_design: Optional[APIDesign]
    review_report: Optional[ReviewReport]

    # ── Metadata ───────────────────────────────────────────────────
    # Tracks which agents have completed successfully.
    # Used by the Supervisor to decide what to run next.
    completed_agents: list[str]

    # Collects all errors encountered during the run.
    # An agent that fails after max_retries adds its error here
    # and the pipeline continues with remaining agents.
    errors: list[str]

    # ── Metrics (populated during execution) ──────────────────────
    # Each entry: {"agent": "requirement", "duration_ms": 1240, "tokens": 850}
    # The load testing layer reads these after each run.
    agent_metrics: list[dict]