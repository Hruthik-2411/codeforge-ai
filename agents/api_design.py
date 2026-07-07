# agents/api_design.py

"""
API Design Agent — sixth agent in the pipeline.

Responsibility:
  Read architecture AND database schema.
  Design a complete REST API: all endpoints, request/response
  schemas, authentication, rate limiting, versioning.

Why it reads database schema:
  API endpoints operate on entities. If the database has a
  'restaurants' table, the API should have GET /restaurants.
  If there's an 'order_items' table, there should be a way
  to add/remove items. The schema tells us what entities exist
  so the API design is grounded, not invented.

What makes a good API design:
  - Every CRUD operation for every major entity
  - Consistent URL patterns (/resources/{id}/sub-resources)
  - Correct HTTP methods (POST creates, PUT replaces, PATCH updates)
  - Realistic response schemas with actual field names from the DB
  - Meaningful status codes (201 for create, 204 for delete, etc.)
  - Auth requirement explicitly set per endpoint
"""

import json
from schemas.pipeline_state import PipelineState
from schemas.artifacts import APIDesign, HTTPMethod
from agents.base_agent import BaseAgent


class APIDesignAgent(BaseAgent):

    def __init__(self):
        super().__init__(agent_name="api_design")

    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:

        project_idea = state["project_idea"]

        # ── Format architecture context ────────────────────────
        arch_section = ""
        arch = state.get("architecture")
        if arch:
            auth_tech = arch.tech_stack.get("auth", "JWT")
            backend_tech = arch.tech_stack.get("backend", "FastAPI")

            arch_section = f"""
ARCHITECTURE CONTEXT:
  Backend technology: {backend_tech}
  Authentication: {auth_tech}  ← use this auth mechanism in all protected endpoints
  Architecture style: {arch.style}
  Scalability: {arch.scalability_notes}
"""

        # ── Format database schema context ─────────────────────
        # This is the most important context for the API agent
        # API endpoints must map to real database entities
        db_section = ""
        db = state.get("db_schema")
        if db:
            # Format each table with its key columns
            # so the LLM knows what fields exist for request/response schemas
            tables_str = ""
            for table in db.tables:
                col_names = [
                    f"{c.name}({c.data_type})"
                    for c in table.columns[:6]  # first 6 columns for brevity
                ]
                tables_str += f"\n  {table.name}: {', '.join(col_names)}"
                if len(table.columns) > 6:
                    tables_str += f" ... +{len(table.columns)-6} more"

            db_section = f"""
DATABASE ENTITIES (your API endpoints MUST map to these tables):
  Database: {db.database_type}
  Tables:{tables_str}

Key relationships:
{chr(10).join(f'  - {r}' for r in db.relationships)}

IMPORTANT: Every endpoint that returns data must use field names
that actually exist in the database schema above.
"""

        # ── Format requirements context ────────────────────────
        req_section = ""
        req = state.get("requirements")
        if req:
            functional_str = "\n".join(
                f"  - {r}" for r in req.functional
            )
            req_section = f"""
FUNCTIONAL REQUIREMENTS (each requirement implies one or more API endpoints):
{functional_str}
"""

        # ── RAG slot ───────────────────────────────────────────
        rag_section = ""
        if rag_context:
            rag_section = f"""
REFERENCE KNOWLEDGE:
{rag_context}
"""

        # Valid HTTP methods for the prompt
        valid_methods = [m.value for m in HTTPMethod]
        schema_str = json.dumps(APIDesign.model_json_schema(), indent=2)

        prompt = f"""You are a senior API architect with expertise in
RESTful API design, OpenAPI specification, and developer experience.

PROJECT:
{project_idea}
{arch_section}{db_section}{req_section}{rag_section}
YOUR TASK:
Design a complete REST API for this project.
Every endpoint must map to a real database entity and a real functional requirement.

REST API DESIGN RULES:

URL PATTERNS:
  Collection:   GET    /resources              → list all
  Create:       POST   /resources              → create new, return 201
  Read one:     GET    /resources/{{id}}         → get by ID, return 200 or 404
  Full update:  PUT    /resources/{{id}}         → replace, return 200
  Partial:      PATCH  /resources/{{id}}         → update fields, return 200
  Delete:       DELETE /resources/{{id}}         → remove, return 204

  Sub-resources: GET /restaurants/{{id}}/menu-items
  Actions:       POST /orders/{{id}}/cancel

HTTP STATUS CODES — use these correctly:
  200: success with body
  201: resource created (POST success)
  204: success without body (DELETE)
  400: bad request (validation failed)
  401: not authenticated
  403: authenticated but not authorised
  404: resource not found
  409: conflict (duplicate email on register)
  422: unprocessable entity (business logic violation)
  429: rate limit exceeded
  500: server error

REQUEST/RESPONSE SCHEMAS — use real field names from the database:
  request_body: null for GET/DELETE, dict of fields for POST/PUT/PATCH
  response_schema: dict of fields returned, matching database column names

AUTH RULES:
  auth_required: false ONLY for: registration, login, public listings
  auth_required: true for: all user-specific data, write operations

ENDPOINT COVERAGE — ensure you design endpoints for:
  - Authentication (register, login, logout, refresh token)
  - Every major entity from the database schema
  - All CRUD operations that the functional requirements imply
  - Any special actions (cancel order, apply discount, track delivery)

OUTPUT SCHEMA:
{schema_str}

RULES:
- Return ONLY valid JSON matching the schema
- method must be one of: {valid_methods}
- endpoints: minimum 10 endpoints covering auth + main entities
- Each endpoint needs: method, path, description, response_schema, auth_required, status_codes
- request_body: include for POST/PUT/PATCH, set to null for GET/DELETE
- rate_limiting: specify a concrete rate like "100 requests/minute per authenticated user"
- No text before or after the JSON

Design the complete API now:"""

        return prompt

    def _run_agent(self, state: PipelineState, prompt: str):
        return self._call_llm_with_retry(
            prompt=prompt,
            output_schema_class=APIDesign,
        )

    def _get_state_update(self, validated_output: APIDesign) -> dict:
        return {"api_design": validated_output}