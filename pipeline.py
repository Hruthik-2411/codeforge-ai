# pipeline.py

"""
Pipeline entry point.

This file is what you run to execute the pipeline:
  python pipeline.py

It:
1. Builds the compiled LangGraph graph (once)
2. Creates the initial PipelineState with just the project_idea
3. Invokes the graph
4. Prints the results
5. Saves the full output to a JSON file in reports/

The pipeline.py file is intentionally simple.
All the complexity is inside the graph, agents, and base class.
This file is just the launcher.
"""

import json
import os
from datetime import datetime
from agents.supervisor import build_pipeline_graph
from schemas.pipeline_state import PipelineState


def run_pipeline(project_idea: str) -> dict:
    """
    Run the full CodeForge AI pipeline for a given project idea.

    Args:
        project_idea: Plain English description of the software to build.

    Returns:
        The final PipelineState as a dict after all agents have run.
        Contains all generated artifacts and metrics.
    """

    # ── Build the graph ────────────────────────────────────────
    # build_pipeline_graph() compiles once per call.
    # In production you'd compile once at module level and reuse.
    # Here we compile per call for clarity — on Day 8 (load testing)
    # we'll optimise this to compile once and invoke many times.
    graph = build_pipeline_graph()

    # ── Create initial state ───────────────────────────────────
    # This is the ONLY thing you provide to the pipeline.
    # Everything else starts as None or empty list.
    # Each agent fills in its slice of the state as it runs.
    initial_state: PipelineState = {
        "project_idea": project_idea,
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

    # ── Run the pipeline ───────────────────────────────────────
    # graph.invoke() is synchronous.
    # It runs every node in sequence, passing state between them.
    # Returns the FINAL state after all nodes have completed.
    #
    # Why invoke() and not stream()?
    # invoke() returns once the entire pipeline finishes.
    # stream() yields state after each node — useful for a UI
    # showing live progress. We use invoke() for now.
    # On Day 11 (frontend) we'll switch to stream().
    print(f"Invoking pipeline for: '{project_idea[:60]}...'")
    start_time = datetime.now()

    final_state = graph.invoke(initial_state)

    end_time = datetime.now()
    duration_seconds = (end_time - start_time).total_seconds()

    # ── Print summary ──────────────────────────────────────────
    _print_pipeline_summary(final_state, duration_seconds)

    # ── Save report ────────────────────────────────────────────
    report_path = _save_report(final_state, project_idea, duration_seconds)
    print(f"\nFull report saved to: {report_path}")

    return final_state


# pipeline.py — replace _print_pipeline_summary with this version

def _print_pipeline_summary(state: dict, duration_seconds: float):
    """Print a complete summary of the pipeline run."""
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"Total duration: {duration_seconds:.1f}s")

    completed = state.get("completed_agents", [])
    print(f"Completed agents ({len(completed)}): {', '.join(completed)}")

    errors = state.get("errors", [])
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")

    # Per-agent metrics table
    metrics = state.get("agent_metrics", [])
    if metrics:
        print(f"\nAgent performance:")
        print(f"  {'Agent':<20} {'Duration':>12} {'LLM Time':>10} {'Tokens':>8} {'Tries':>6}")
        print(f"  {'-'*20} {'-'*12} {'-'*10} {'-'*8} {'-'*6}")
        for m in metrics:
            print(
                f"  {m['agent']:<20} "
                f"{m.get('total_duration_ms', 0):>10.0f}ms "
                f"{m.get('llm_duration_ms', 0):>8.0f}ms "
                f"{m.get('output_tokens', 0):>8} "
                f"{m.get('attempts', 0):>6}"
            )
        total_tokens = sum(m.get('output_tokens', 0) for m in metrics)
        total_llm_ms = sum(m.get('llm_duration_ms', 0) for m in metrics)
        print(f"\n  Total LLM time: {total_llm_ms:.0f}ms | Total output tokens: {total_tokens}")

    # Execution plan
    plan = state.get("execution_plan")
    if plan:
        print(f"\nExecution Plan ({plan.estimated_complexity} complexity):")
        for task in plan.tasks:
            deps = f" ← {', '.join(task.depends_on)}" if task.depends_on else ""
            print(f"  {task.task_id} [{task.agent}]{deps}")

    # Requirements summary
    req = state.get("requirements")
    if req:
        print(f"\nRequirements extracted:")
        print(f"  Functional:       {len(req.functional)} items")
        print(f"  Non-functional:   {len(req.non_functional)} items")
        print(f"  Constraints:      {len(req.constraints)} items")
        print(f"  Ambiguities:      {len(req.ambiguities)} items")
        print(f"  Priority features:{len(req.priority_features)} items")

    # Architecture summary
    arch = state.get("architecture")
    if arch:
        print(f"\nArchitecture:")
        print(f"  Style:      {arch.style}")
        print(f"  Components: {len(arch.components)}")
        for c in arch.components:
            print(f"    - {c.name} ({c.technology})")

    # Database summary
    db = state.get("db_schema")
    if db:
        print(f"\nDatabase ({db.database_type}):")
        print(f"  Tables: {len(db.tables)}")
        for t in db.tables:
            print(f"    - {t.name} ({len(t.columns)} columns)")

    # API summary
    api = state.get("api_design")
    if api:
        print(f"\nAPI Design:")
        print(f"  Base URL:     {api.base_url}")
        print(f"  Auth:         {api.authentication}")
        print(f"  Endpoints:    {len(api.endpoints)}")
        print(f"  Rate limit:   {api.rate_limiting}")

    # Review report — the quality gate
    review = state.get("review_report")
    if review:
        approved = "YES" if review.approved_for_implementation else "NO"
        print(f"\nReview Report:")
        print(f"  Overall quality:     {review.overall_quality}")
        print(f"  Consistency score:   {review.consistency_score:.2f}/1.0")
        print(f"  Findings:            {len(review.findings)}")
        print(f"  Critical issues:     {review.critical_issues_count}")
        print(f"  Approved:            {approved}")
        print(f"  Summary: {review.summary[:200]}")
        if review.findings:
            print(f"\n  Findings breakdown:")
            for f in review.findings:
                print(f"    [{f.severity.upper()}] {f.component}: {f.issue[:80]}")

    print("="*60)

def _save_report(state: dict, project_idea: str, duration_seconds: float) -> str:
    """
    Saves the full pipeline output to a JSON file.

    The state contains Pydantic model objects.
    We need to convert them to dicts for JSON serialisation.
    Pydantic's model_dump() does this recursively.

    Why save to JSON?
    - Reproducibility: you can re-examine any past run
    - Load testing: the evaluator reads these files to score quality
    - Portfolio: you can show concrete output in interviews
    """
    os.makedirs("reports", exist_ok=True)

    # Build a serialisable version of the state.
    # Pydantic objects have model_dump() — dicts and lists are fine.
    # None values serialise to null in JSON.
    def make_serialisable(obj):
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        elif isinstance(obj, list):
            return [make_serialisable(i) for i in obj]
        elif isinstance(obj, dict):
            return {k: make_serialisable(v) for k, v in obj.items()}
        return obj

    report = {
        "project_idea": project_idea,
        "run_timestamp": datetime.now().isoformat(),
        "total_duration_seconds": duration_seconds,
        "pipeline_state": make_serialisable(state),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"reports/run_{timestamp}.json"

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return filename


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # The project idea to run the pipeline on.
    # Change this to test different projects.
    project_idea = """
    Build a food delivery platform called QuickEats.
    Users can browse restaurants, view menus, add items to a cart,
    place orders, and track delivery in real time.
    Restaurant owners can manage their menus and view incoming orders.
    The platform should support 10,000 concurrent users and
    process payments via Stripe integration.
    """

    final_state = run_pipeline(project_idea.strip())