# agents/database.py

"""
Database Agent — fifth agent in the pipeline.

Responsibility:
  Read the architecture decisions and design a complete
  database schema: tables, columns, types, relationships,
  indexes, and design justifications.

Key principle:
  The architecture agent already chose the database technology.
  This agent RESPECTS that choice and designs for it.
  If architecture chose PostgreSQL, the schema uses SQL types.
  If architecture chose MongoDB, the schema describes collections.

What makes a good database schema output:
  - Every table has a clear single responsibility (one entity per table)
  - Primary keys are explicit (UUID vs auto-increment justified)
  - Foreign keys are explicitly named with the referenced table.column
  - Indexes are on columns used in WHERE clauses and JOINs
  - Design decisions explain WHY choices were made
"""

import json
from schemas.pipeline_state import PipelineState
from schemas.artifacts import DatabaseSchema
from agents.base_agent import BaseAgent


class DatabaseAgent(BaseAgent):

    def __init__(self):
        super().__init__(agent_name="database")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:

        project_idea = state["project_idea"]

        # ── Format architecture context ────────────────────────
        # Database choices must align with architecture decisions
        arch_section = ""
        arch = state.get("architecture")
        if arch:
            # Extract the components that imply database entities
            components_str = "\n".join(
                f"  - {c.name}: {c.responsibility}"
                for c in arch.components
            )
            db_tech = arch.tech_stack.get("database", "PostgreSQL")
            cache_tech = arch.tech_stack.get("cache", "None specified")

            arch_section = f"""
ARCHITECTURE DECISIONS (your schema must align with these):
  Architecture style: {arch.style}
  Database technology: {db_tech}  ← design your schema FOR this technology
  Cache layer: {cache_tech}
  Scalability approach: {arch.scalability_notes}

System components (these imply the main entities in your schema):
{components_str}
"""

        # ── Format requirements context ────────────────────────
        # Requirements tell us what operations the DB must support
        req_section = ""
        req = state.get("requirements")
        if req:
            functional_str = "\n".join(
                f"  - {r}" for r in req.functional
            )
            nfr_str = "\n".join(
                f"  - {r}" for r in req.non_functional
            )
            req_section = f"""
FUNCTIONAL REQUIREMENTS (these imply entities and relationships):
{functional_str}

NON-FUNCTIONAL REQUIREMENTS (these drive indexing and design decisions):
{nfr_str}
"""

        # ── RAG slot ───────────────────────────────────────────
        rag_section = ""
        if rag_context:
            rag_section = f"""
REFERENCE KNOWLEDGE:
{rag_context}
"""

        schema_str = json.dumps(DatabaseSchema.model_json_schema(), indent=2)

        prompt = f"""You are a senior database architect with deep expertise
in relational database design, normalisation, and performance optimisation.

PROJECT:
{project_idea}
{arch_section}{req_section}{rag_section}
YOUR TASK:
Design a complete, production-ready database schema for this project.

SCHEMA DESIGN RULES:

TABLE DESIGN:
- One table per entity (users, restaurants, menu_items, orders, etc.)
- Every table needs a primary key — justify UUID vs INTEGER
  UUID: use when records are created across distributed services
  INTEGER (SERIAL): use when a single service owns all inserts
- Table names: plural snake_case (users, order_items, not User, OrderItem)
- Column names: singular snake_case (user_id, created_at)

COLUMN DESIGN:
- Be explicit about data types with size:
  VARCHAR(255) for emails, names
  TEXT for long descriptions
  DECIMAL(10,2) for monetary amounts — NEVER use FLOAT for money
  TIMESTAMP WITH TIME ZONE for all timestamps
  BOOLEAN for flags
  INTEGER or BIGINT for counts
- nullable: false for required fields, true for optional
- Every foreign key column must be explicitly marked

RELATIONSHIP DESIGN:
- State every relationship in plain English:
  "One user has many orders (users.id → orders.user_id)"
  "One order has many order_items (orders.id → order_items.order_id)"
- Include junction tables for many-to-many relationships

INDEX DESIGN:
- Index every foreign key column (used in JOINs)
- Index columns used in WHERE clauses frequently
  (e.g. email for login lookup, status for order filtering)
- Do NOT index every column — over-indexing slows writes

DESIGN DECISIONS:
- Explain non-obvious choices: why UUID, why soft delete, why denormalisation
- Reference specific requirements that drove each decision

OUTPUT SCHEMA:
{schema_str}

RULES:
- Return ONLY valid JSON matching the schema
- tables: minimum 4 tables (this project requires multiple entities)
- Each table: minimum 4 columns including primary key and timestamps
- relationships: minimum 3 explicit relationship descriptions
- design_decisions: minimum 3 justified decisions
- No text before or after the JSON

Design the database schema now:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=DatabaseSchema,
        )

    def _get_state_update(self, validated_output: DatabaseSchema) -> dict:
        return {"db_schema": validated_output}