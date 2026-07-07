# rag/retriever.py

"""
RAG retriever — the interface agents use.

Agents don't interact with VectorStore directly.
They call retriever.get_context(query) and get back
a formatted string ready to insert into their prompt.

Why this abstraction layer?
  - Agents don't need to know about Qdrant or embeddings
  - We can swap retrieval strategies without touching agents
  - Formatting logic (how to present retrieved chunks) lives here
  - Fallback behaviour (if Qdrant is unavailable) lives here
"""

from rag.store import VectorStore
from config import config


class RAGRetriever:
    """
    High-level retrieval interface for agents.

    Instantiated once and shared across all agents via base_agent.py.
    """

    def __init__(self):
        print("Initialising RAG retriever...")
        try:
            self.store = VectorStore()
            count = self.store.collection_count()
            self.available = count > 0
            if self.available:
                print(f"RAG retriever ready. {count} knowledge chunks available.")
            else:
                print("RAG retriever connected but collection is empty.")
                print("Run 'python ingest_knowledge.py' to populate it.")
        except Exception as e:
            # If Qdrant is unavailable, RAG degrades gracefully.
            # Agents continue without RAG context rather than crashing.
            self.store = None
            self.available = False
            print(f"RAG unavailable (Qdrant connection failed): {e}")
            print("Pipeline will continue without RAG context.")

    def get_context(self, query: str, top_k: int = None) -> str:
        """
        Retrieve relevant knowledge chunks for a query.

        Called by agents in _build_prompt() before constructing
        the full LLM prompt.

        Returns:
          A formatted string of relevant knowledge chunks,
          ready to insert into the prompt as REFERENCE KNOWLEDGE.
          Returns empty string if RAG is unavailable or no results found.

        Format:
          [Source: architecture_patterns.txt | Relevance: 0.87]
          <chunk text>

          [Source: scalability_patterns.txt | Relevance: 0.79]
          <chunk text>
        """
        if not self.available or self.store is None:
            return ""

        if top_k is None:
            top_k = config.rag_top_k

        try:
            results = self.store.search(query, top_k=top_k)

            if not results:
                return ""

            # Format results as a readable context block
            # Include source and score so the LLM knows
            # the provenance and confidence of each chunk
            formatted_chunks = []
            for r in results:
                chunk = (
                    f"[Source: {r['source']} | Relevance: {r['score']}]\n"
                    f"{r['text']}"
                )
                formatted_chunks.append(chunk)

            return "\n\n".join(formatted_chunks)

        except Exception as e:
            print(f"  RAG retrieval error (continuing without context): {e}")
            return ""

    def get_agent_query(self, agent_name: str, state: dict) -> str:
        """
        Build a search query appropriate for each agent type.

        Each agent needs different knowledge:
          - planner: project complexity, task decomposition
          - requirement: requirement elicitation, functional vs NFR
          - architecture: design patterns, technology selection
          - database: schema design, indexing, normalisation
          - api_design: REST conventions, auth patterns, pagination
          - reviewer: review criteria, consistency checks

        The query is a short natural-language phrase that describes
        what kind of knowledge the agent needs. It's embedded and
        searched against the knowledge base.
        """
        project_idea = state.get("project_idea", "")

        # Agent-specific query templates
        # These are designed to retrieve the most relevant chunks
        # from our specific knowledge base files
        queries = {
            "planner": (
                f"software project planning task decomposition complexity estimation"
            ),
            "requirement": (
                f"software requirements analysis functional non-functional "
                f"requirements elicitation {project_idea[:50]}"
            ),
            "architecture": (
                f"software architecture design patterns technology selection "
                f"scalability {project_idea[:50]}"
            ),
            "database": (
                f"database schema design indexing strategy normalisation "
                f"primary key foreign key {project_idea[:50]}"
            ),
            "api_design": (
                f"REST API design best practices authentication rate limiting "
                f"HTTP status codes pagination {project_idea[:50]}"
            ),
            "reviewer": (
                f"software architecture review consistency completeness "
                f"security best practices {project_idea[:50]}"
            ),
        }

        return queries.get(agent_name, project_idea)