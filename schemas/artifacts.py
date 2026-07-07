# schemas/artifacts.py

"""
Pydantic models for every agent's output.

These are the contracts of the system.
An agent's job is to produce one of these objects — nothing more.

Design principles applied here:
- Every field has a description= — this feeds directly into the JSON schema
  we pass to the LLM in the prompt. Better descriptions = better outputs.
- Use list[str] over str for things that are naturally enumerable.
  A list is easier for the LLM to populate than a complex nested structure.
- Optional fields have defaults — required fields have none.
  This makes ValidationError messages precise about what's actually missing.
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ─────────────────────────────────────────────
# Planner agent output
# ─────────────────────────────────────────────

class TaskItem(BaseModel):
    """A single task in the execution plan."""

    task_id: str = Field(
        description="Unique identifier like 'task_001', 'task_002'"
    )
    agent: str = Field(
        description="Which agent handles this: requirement, architecture, database, api_design, reviewer"
    )
    description: str = Field(
        description="One sentence describing what this task produces"
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="List of task_ids that must complete before this task starts"
    )


class ExecutionPlan(BaseModel):
    """
    Planner agent output.
    Defines the ordered list of tasks the Supervisor will execute.
    """

    project_summary: str = Field(
        description="One paragraph summary of what the project is and does"
    )
    tasks: list[TaskItem] = Field(
        description="Ordered list of tasks to execute, respecting dependencies"
    )
    estimated_complexity: str = Field(
        description="low, medium, or high based on scope"
    )

    # Class method to return the JSON schema as a formatted string.
    # This gets embedded directly in the LLM prompt.
    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()


# ─────────────────────────────────────────────
# Requirement agent output
# ─────────────────────────────────────────────

class Requirements(BaseModel):
    """
    Requirement agent output.

    Separates functional requirements (what the system DOES)
    from non-functional requirements (how well it does it)
    from constraints (what limits the solution).

    This distinction matters for the Architecture agent downstream —
    NFRs like "must handle 10k concurrent users" directly drive
    architecture decisions like choosing async vs sync, SQL vs NoSQL.
    """

    functional: list[str] = Field(
        description="List of functional requirements — features the system must have. "
                    "Each item starts with 'The system must...' or 'Users can...'"
    )
    non_functional: list[str] = Field(
        description="List of non-functional requirements — performance, security, scalability. "
                    "E.g. 'Response time under 200ms for search', 'Support 1000 concurrent users'"
    )
    constraints: list[str] = Field(
        description="Technical or business constraints. "
                    "E.g. 'Must use PostgreSQL', 'Budget limits cloud spend to $500/month'"
    )
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Questions that need clarification before implementation. "
                    "E.g. 'Is user authentication required?' if not specified."
    )
    priority_features: list[str] = Field(
        description="Top 3-5 features that define the core MVP"
    )

    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()


# ─────────────────────────────────────────────
# Architecture agent output
# ─────────────────────────────────────────────

class ArchitectureStyle(str, Enum):
    """
    Why Enum? The LLM can hallucinate architecture names.
    Enum restricts it to valid choices we can actually explain.
    str + Enum means the value IS the string — JSON serializable directly.
    """
    MONOLITHIC = "monolithic"
    MICROSERVICES = "microservices"
    SERVERLESS = "serverless"
    EVENT_DRIVEN = "event_driven"
    LAYERED = "layered"


class ServiceComponent(BaseModel):
    """A single service or component in the architecture."""
    name: str = Field(description="Component name, e.g. 'Auth Service', 'API Gateway'")
    responsibility: str = Field(description="What this component does in one sentence")
    technology: str = Field(description="Specific technology, e.g. 'FastAPI', 'Redis', 'PostgreSQL'")
    communicates_with: list[str] = Field(
        default_factory=list,
        description="Names of other components this one calls or sends data to"
    )


class Architecture(BaseModel):
    """
    Architecture agent output.

    The RAG context this agent receives will contain design pattern docs,
    technology comparison references, and architecture best practices.
    That's why it can produce grounded technology recommendations
    instead of generic ones.
    """

    style: ArchitectureStyle = Field(
        description="Overall architectural style for this system"
    )
    rationale: str = Field(
        description="Why this architecture style fits the requirements. "
                    "Reference specific non-functional requirements that drove this decision."
    )
    components: list[ServiceComponent] = Field(
        description="All major services and components in the system"
    )
    tech_stack: dict[str, str] = Field(
        description="Technology choices by layer. Keys: frontend, backend, database, cache, "
                    "queue, auth, deployment. Values: specific technology name."
    )
    scalability_notes: str = Field(
        description="How the system scales under increased load — "
                    "horizontal vs vertical, stateless vs stateful components"
    )
    security_considerations: list[str] = Field(
        description="Key security measures — auth approach, data encryption, API security"
    )

    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()


# ─────────────────────────────────────────────
# Database agent output
# ─────────────────────────────────────────────

class ColumnDefinition(BaseModel):
    """A single column in a database table."""
    name: str = Field(description="Column name in snake_case")
    data_type: str = Field(description="SQL data type: VARCHAR(255), INTEGER, TIMESTAMP, etc.")
    nullable: bool = Field(default=True, description="Whether this column can be NULL")
    primary_key: bool = Field(default=False)
    foreign_key: Optional[str] = Field(
        default=None,
        description="Reference if this is a FK, e.g. 'users.id'"
    )
    description: str = Field(description="What this column stores")


class TableDefinition(BaseModel):
    """A single database table."""
    name: str = Field(description="Table name in snake_case, plural: users, orders, products")
    description: str = Field(description="What entity this table represents")
    columns: list[ColumnDefinition]
    indexes: list[str] = Field(
        default_factory=list,
        description="Column names to index for query performance"
    )


class DatabaseSchema(BaseModel):
    """
    Database agent output.

    Produces a complete schema the developer can turn into
    migration files. The relationships field captures ERD
    information separately from the tables, making it
    easy to generate an ER diagram later.
    """

    database_type: str = Field(
        description="PostgreSQL, MySQL, MongoDB, DynamoDB — justified by requirements"
    )
    tables: list[TableDefinition] = Field(
        description="All tables in the schema"
    )
    relationships: list[str] = Field(
        description="Relationships between tables in plain English. "
                    "E.g. 'One user has many orders (users.id → orders.user_id)'"
    )
    design_decisions: list[str] = Field(
        description="Key schema design choices and why. "
                    "E.g. 'Used UUID instead of integer IDs for distributed insert safety'"
    )

    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()


# ─────────────────────────────────────────────
# API Design agent output
# ─────────────────────────────────────────────

class HTTPMethod(str, Enum):
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"


class APIEndpoint(BaseModel):
    """A single REST API endpoint."""
    method: HTTPMethod
    path: str = Field(description="URL path with params in braces: /users/{user_id}/orders")
    description: str = Field(description="What this endpoint does")
    request_body: Optional[dict] = Field(
        default=None,
        description="Request body fields and types for POST/PUT/PATCH"
    )
    response_schema: dict = Field(
        description="Response body fields and types"
    )
    auth_required: bool = Field(default=True)
    status_codes: list[int] = Field(
        description="Possible HTTP status codes: 200, 201, 400, 401, 404, 500"
    )


class APIDesign(BaseModel):
    """
    API Design agent output.
    Produces a complete REST API specification.
    """

    base_url: str = Field(
        description="Base URL pattern, e.g. '/api/v1'"
    )
    authentication: str = Field(
        description="Auth mechanism: JWT Bearer, API Key, OAuth2, session cookies"
    )
    endpoints: list[APIEndpoint] = Field(
        description="All API endpoints grouped logically"
    )
    rate_limiting: str = Field(
        description="Rate limiting strategy: e.g. '100 requests/minute per IP'"
    )
    versioning_strategy: str = Field(
        description="How API versions are managed: URL path, header, query param"
    )

    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()


# ─────────────────────────────────────────────
# Reviewer agent output
# ─────────────────────────────────────────────

class ReviewFinding(BaseModel):
    """A single finding from the review."""
    severity: str = Field(
        description="critical, warning, or suggestion"
    )
    component: str = Field(
        description="Which agent's output this finding is about: "
                    "requirements, architecture, database, api_design"
    )
    issue: str = Field(description="What the problem or observation is")
    recommendation: str = Field(description="Specific actionable fix")


class ReviewReport(BaseModel):
    """
    Reviewer agent output.

    The Reviewer is the only agent that reads ALL previous outputs.
    It cross-validates them — e.g. does every DB table referenced in
    the API design actually exist in the database schema?
    Does the architecture support the non-functional requirements?

    This is the quality gate before the final blueprint is produced.
    """

    overall_quality: str = Field(
        description="excellent, good, needs_revision, or poor"
    )
    consistency_score: float = Field(
        description="0.0 to 1.0 — how consistent are all artifacts with each other"
    )
    findings: list[ReviewFinding] = Field(
        description="All issues found across all artifacts"
    )
    critical_issues_count: int = Field(
        description="Number of critical issues that must be fixed before implementation"
    )
    approved_for_implementation: bool = Field(
        description="True only if no critical issues exist"
    )
    summary: str = Field(
        description="One paragraph executive summary of the review"
    )

    @classmethod
    def schema_for_prompt(cls) -> str:
        return cls.model_json_schema().__str__()