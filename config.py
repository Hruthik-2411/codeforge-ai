# config.py

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# load_dotenv() reads the .env file and writes each line into os.environ.
# It does NOT overwrite variables already set in the environment,
# so if you set GROQ_API_KEY in your system environment, that takes priority.
load_dotenv()


@dataclass
class Config:
    """
    Central configuration for the entire CodeForge AI system.

    Why dataclass instead of pydantic BaseSettings here?
    This is a pure Python project with no web framework.
    dataclass is stdlib — zero extra dependencies.
    Pydantic is used where it matters: agent output validation.
    """

    # --- Groq LLM ---
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))

    # llama-3.3-70b-versatile: best reasoning on Groq free tier.
    # "versatile" means it handles both chat and structured output well.
    llm_model: str = "llama-3.3-70b-versatile"

    # Max tokens the LLM generates per call.
    # 2048 is enough for any single agent's structured JSON output.
    # Higher = slower + more expensive on paid tiers.
    llm_max_tokens: int = 2048

    # Temperature controls randomness.
    # 0.1 = nearly deterministic — we WANT consistent structured output.
    # High temperature makes JSON outputs unpredictable and breaks validation.
    llm_temperature: float = 0.1

    # --- Qdrant Vector DB ---
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", ""))
    qdrant_api_key: str = field(default_factory=lambda: os.getenv("QDRANT_API_KEY", ""))
    qdrant_collection: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION", "codeforge_knowledge")
    )

    # --- Embedding model ---
    # BAAI/bge-base-en-v1.5: 768-dimensional embeddings.
    # Chosen because: open source, runs on CPU, excellent retrieval quality,
    # used in production RAG systems at scale.
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # Qdrant vector size must match embedding dimensions exactly.
    # bge-base-en-v1.5 produces 768-dim vectors.
    embedding_dimension: int = 768

    # --- RAG retrieval ---
    # How many chunks to retrieve per agent query.
    # 3 is the sweet spot: enough context, not too much noise.
    rag_top_k: int = 3

    # --- Agent retry ---
    # How many times an agent retries if Pydantic validation fails.
    # 3 is industry standard — more than 3 means your prompt is broken,
    # not the LLM response.
    max_retries: int = 3

    # --- Load testing ---
    # Default concurrency levels to test.
    load_test_concurrency_levels: list = field(
        default_factory=lambda: [1, 5, 10, 25, 50]
    )

    # Timeout per pipeline run in seconds.
    # 120s = 2 minutes. A full 5-agent pipeline at Groq free tier
    # takes ~20-40s normally. 120s gives room under load.
    pipeline_timeout_seconds: int = 120

    # --- Output ---
    reports_dir: str = "reports"
    knowledge_base_dir: str = "knowledge_base/docs"

    def __post_init__(self):
        """
        Validation runs automatically after __init__.
        This is the fail-fast check — if keys are missing,
        we know immediately, not when the first agent tries to call Groq.
        """
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Get your free key at console.groq.com and add it to .env"
            )
        # Qdrant keys validated lazily — only needed from Day 5 onward.
        # We don't block startup if Qdrant isn't configured yet.


# Singleton — instantiated once here, imported everywhere else.
# Python's module cache means this __post_init__ runs exactly once
# per process lifetime, no matter how many files import config.
config = Config()