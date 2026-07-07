# agents/base_agent.py

import json
import time
import re
from abc import ABC, abstractmethod
from typing import Any, Type, TYPE_CHECKING
from pydantic import BaseModel, ValidationError
from groq import Groq

from config import config
from schemas.pipeline_state import PipelineState

if TYPE_CHECKING:
    from rag.retriever import RAGRetriever

# ── Module-level singleton ─────────────────────────────────────────────────
# Stored at MODULE level, not class level.
#
# Why module-level?
#   LangGraph serialises and deserialises node objects between executions.
#   Class-level variables (cls._retriever) can be reset by this process
#   because pickling recreates the class fresh.
#   Module-level globals live in sys.modules — Python's import cache —
#   which is process-global and never touched by pickling.
#
# Result: RAGRetriever is created exactly once per process lifetime,
# no matter how many agents run or how many pipeline invocations happen.
# The BAAI embedding model (140MB) loads once. Qdrant connects once.
_RETRIEVER_INSTANCE: "RAGRetriever | None" = None


def _get_global_retriever() -> "RAGRetriever":
    """
    Module-level lazy singleton accessor.

    First call: creates RAGRetriever → loads BAAI model → connects Qdrant
    All subsequent calls: returns cached instance in microseconds

    The import is inside this function to avoid circular imports.
    rag/retriever.py → rag/store.py → rag/embedder.py → config
    None of those import from agents/, so no circular dependency.
    But importing at module level here would force the import at
    startup before config is fully loaded.
    """
    global _RETRIEVER_INSTANCE
    if _RETRIEVER_INSTANCE is None:
        from rag.retriever import RAGRetriever
        _RETRIEVER_INSTANCE = RAGRetriever()
    return _RETRIEVER_INSTANCE


# ──────────────────────────────────────────────────────────────────────────

class AgentExecutionError(Exception):
    """
    Raised when an agent fails all retry attempts.

    Carries the agent name so the pipeline can log which agent failed
    and continue with remaining agents rather than crashing entirely.
    """
    def __init__(self, agent_name: str, message: str):
        self.agent_name = agent_name
        super().__init__(f"[{agent_name}] {message}")


class BaseAgent(ABC):
    """
    Abstract base class for all CodeForge AI pipeline agents.

    Subclasses MUST implement these 3 abstract methods:
      _build_prompt(state, rag_context) → str
        Build the complete LLM prompt for this agent.

      _run_agent(state, prompt) → tuple[Any, dict]
        Call _call_llm_with_retry with the correct Pydantic schema.
        Every subclass implements this as one line:
          return self._call_llm_with_retry(prompt, YourSchemaClass)

      _get_state_update(validated_output) → dict
        Map validated output to the correct state key.
        Every subclass implements this as one line:
          return {"your_state_key": validated_output}

    Subclasses INHERIT (never touch):
      _get_system_prompt()     → shared LLM system prompt
      _extract_json(text)      → handles all LLM response formats
      _call_llm_with_retry()   → Groq call + Pydantic validation + retry
      run(state)               → LangGraph entry point with RAG + metrics
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name

        # Groq client — one per agent instance.
        # Each agent runs sequentially so one client per agent is fine.
        # The client manages its own HTTP connection pool internally.
        self.client = Groq(api_key=config.groq_api_key)

        print(f"  Agent initialized: {self.agent_name}")

    # ──────────────────────────────────────────────────────────────
    # Abstract methods — subclasses MUST implement all three
    # ──────────────────────────────────────────────────────────────

    @abstractmethod
    def _build_prompt(self, state: PipelineState, rag_context: str = "") -> str:
        """
        Build the complete prompt string for this agent's LLM call.

        Args:
            state:       current pipeline state — read-only
            rag_context: relevant text retrieved from Qdrant,
                         formatted and ready to insert into prompt.
                         Empty string if RAG unavailable.

        Returns:
            Complete prompt string to send as the user message to Groq.
            The system message is handled separately by _get_system_prompt().
        """
        pass

    @abstractmethod
    def _run_agent(self, state: PipelineState, prompt: str) -> tuple[Any, dict]:
        """
        Call _call_llm_with_retry with this agent's output schema.

        Every subclass implements this identically except for the schema:
            return self._call_llm_with_retry(prompt, RequirementSchema)

        Why abstract instead of inferred?
            Each agent knows its own output schema (Requirements, Architecture, etc).
            The base class doesn't. Making this explicit keeps schema coupling
            inside the agent file, not in the base class.
        """
        pass

    @abstractmethod
    def _get_state_update(self, validated_output: Any) -> dict:
        """
        Map the validated Pydantic object to the correct PipelineState key.

        Every subclass implements this identically except for the key name:
            return {"requirements": validated_output}

        LangGraph merges this dict into the shared pipeline state.
        Only return the key(s) this agent changes — LangGraph keeps
        everything else untouched.
        """
        pass

    # ──────────────────────────────────────────────────────────────
    # Shared system prompt — identical for all agents
    # ──────────────────────────────────────────────────────────────

    def _get_system_prompt(self) -> str:
        """
        System prompt establishing the LLM's role and output contract.

        Combined with temperature=0.1 in config, this maximises the
        probability of getting valid JSON on the first attempt.

        Temperature controls randomness:
          0.0 = completely deterministic
          0.1 = nearly deterministic — correct for structured output
          1.0 = highly random — wrong for structured output
        """
        return (
            "You are an expert software architect and engineering analyst. "
            "Your role is to analyze software project requirements and produce "
            "structured engineering artifacts.\n\n"
            "CRITICAL RULES:\n"
            "1. You MUST respond with ONLY valid JSON — no preamble, no explanation, "
            "no markdown code fences, no text before or after the JSON.\n"
            "2. Your JSON MUST exactly match the schema provided in the prompt.\n"
            "3. All required fields must be present with the correct types.\n"
            "4. String fields must be non-empty. List fields must have at least one item.\n"
            "5. If asked to retry after a validation error, read the error carefully "
            "and fix exactly what it describes."
        )

    # ──────────────────────────────────────────────────────────────
    # JSON extraction — handles all LLM response formats
    # ──────────────────────────────────────────────────────────────

    def _extract_json(self, text: str) -> str:
        """
        Extract raw JSON string from an LLM response.

        LLMs don't always follow the system prompt perfectly.
        Three extraction strategies tried in order:

        Strategy 1 — whole response is valid JSON:
          The ideal case. LLM followed instructions perfectly.

        Strategy 2 — JSON wrapped in markdown code fences:
          Handles: ```json\n{...}\n``` and ```\n{...}\n```
          Common because LLMs are trained on GitHub where code is fenced.

        Strategy 3 — JSON with surrounding prose:
          Handles: "Here is the analysis:\n{...}\nHope this helps!"
          Regex finds the first { and last } and extracts everything between.

        Raises ValueError if all three fail → triggers retry with
        error feedback so the LLM knows to fix its format.
        """
        text = text.strip()

        # Strategy 1: whole response is valid JSON
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

        # Strategy 2: strip markdown code fences
        fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
        fence_match = re.search(fence_pattern, text)
        if fence_match:
            candidate = fence_match.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

        # Strategy 3: find outermost { } block
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if brace_match:
            candidate = brace_match.group(0)
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

        raise ValueError(
            f"Could not extract valid JSON from LLM response. "
            f"First 200 chars of response: {text[:200]}"
        )

    # ──────────────────────────────────────────────────────────────
    # Core LLM call with retry and metrics collection
    # ──────────────────────────────────────────────────────────────

    def _call_llm_with_retry(
        self,
        prompt: str,
        output_schema_class: Type[BaseModel],
    ) -> tuple[BaseModel, dict]:
        """
        Call Groq, validate output with Pydantic, retry on failure.

        Returns: (validated_pydantic_object, metrics_dict)

        metrics_dict keys:
          agent:              agent name
          total_duration_ms:  wall clock time for all attempts
          llm_duration_ms:    time spent in Groq API calls only
          input_tokens:       tokens sent to Groq (accumulated across retries)
          output_tokens:      tokens received from Groq (accumulated)
          attempts:           how many tries it took (1, 2, or 3)
          success:            True if validation passed, False if all failed

        Retry strategy — self-correcting structured output:
          Attempt 1: send the original prompt
          Attempt 2: original prompt + "Error: [exact Pydantic error]. Fix it."
          Attempt 3: same as attempt 2 with updated error

        The LLM receives the exact Pydantic ValidationError message
        on retries. This tells it specifically which field failed and why,
        making correction much more likely than a generic "try again".
        """
        metrics = {
            "agent":            self.agent_name,
            "total_duration_ms": 0,
            "llm_duration_ms":  0,
            "input_tokens":     0,
            "output_tokens":    0,
            "attempts":         0,
            "success":          False,
        }

        start_total = time.perf_counter()
        current_prompt = prompt
        last_error = None

        for attempt in range(1, config.max_retries + 1):
            metrics["attempts"] = attempt

            # On retry: append the exact validation error to the prompt
            # so the LLM knows precisely what field to fix
            if attempt > 1 and last_error:
                current_prompt = (
                    f"{prompt}\n\n"
                    f"CORRECTION NEEDED — Your previous response failed validation.\n"
                    f"Error: {last_error}\n\n"
                    f"Fix the exact field(s) mentioned in the error and return "
                    f"valid JSON matching the schema. Return ONLY the corrected JSON."
                )

            try:
                # ── Groq API call ──────────────────────────────────
                llm_start = time.perf_counter()

                response = self.client.chat.completions.create(
                    model=config.llm_model,
                    messages=[
                        {"role": "system", "content": self._get_system_prompt()},
                        {"role": "user",   "content": current_prompt},
                    ],
                    temperature=config.llm_temperature,
                    max_tokens=config.llm_max_tokens,
                )

                llm_duration = (time.perf_counter() - llm_start) * 1000
                metrics["llm_duration_ms"] += llm_duration

                # Accumulate token counts across all attempts
                if response.usage:
                    metrics["input_tokens"]  += response.usage.prompt_tokens
                    metrics["output_tokens"] += response.usage.completion_tokens

                response_text = response.choices[0].message.content or ""

                # ── JSON extraction ────────────────────────────────
                # Three strategies: raw JSON → fenced → prose-wrapped
                json_str = self._extract_json(response_text)

                # ── Pydantic validation ────────────────────────────
                # model_validate_json: parses JSON string AND validates
                # against the schema in one step.
                # Raises ValidationError with field-level detail if invalid.
                # That error message goes back to the LLM on next attempt.
                validated_output = output_schema_class.model_validate_json(json_str)

                # ── Success ────────────────────────────────────────
                metrics["success"] = True
                metrics["total_duration_ms"] = (
                    time.perf_counter() - start_total
                ) * 1000

                print(
                    f"  [{self.agent_name}] Attempt {attempt}/{config.max_retries} "
                    f"— SUCCESS "
                    f"({metrics['llm_duration_ms']:.0f}ms, "
                    f"{metrics['output_tokens']} output tokens)"
                )

                return validated_output, metrics

            except (ValidationError, ValueError, json.JSONDecodeError) as e:
                # Schema violation or JSON extraction failure.
                # Store error, continue to next attempt.
                last_error = str(e)
                print(
                    f"  [{self.agent_name}] Attempt {attempt}/{config.max_retries} "
                    f"— FAILED: {last_error[:120]}"
                )

                if attempt == config.max_retries:
                    metrics["total_duration_ms"] = (
                        time.perf_counter() - start_total
                    ) * 1000
                    raise AgentExecutionError(
                        self.agent_name,
                        f"Failed after {config.max_retries} attempts. "
                        f"Last error: {last_error}"
                    )

            except Exception as e:
                # Unexpected error: network failure, auth error, timeout.
                # Don't retry — raise immediately so the pipeline
                # knows this is a system error, not a schema error.
                metrics["total_duration_ms"] = (
                    time.perf_counter() - start_total
                ) * 1000
                raise AgentExecutionError(
                    self.agent_name,
                    f"Unexpected error on attempt {attempt}: {str(e)}"
                )

    # ──────────────────────────────────────────────────────────────
    # LangGraph entry point — called by the graph engine
    # ──────────────────────────────────────────────────────────────

    def run(self, state: PipelineState) -> dict:
        """
        LangGraph calls this method for every agent node.

        Contract with LangGraph:
          Input:  full PipelineState (read access to all fields)
          Output: dict of ONLY the keys this agent changed
                  LangGraph merges this into the shared state
                  Everything not in the returned dict stays unchanged

        Execution flow:
          1. RAG retrieval — query Qdrant for relevant knowledge
          2. Build prompt — combine state + RAG context
          3. LLM call with retry — get validated Pydantic object
          4. Record metrics — timing + token counts for load testing
          5. Record completion — append agent name to completed list
          6. Return state updates — LangGraph merges these

        Error handling:
          RAG failure: degrade gracefully — agent runs without context
          LLM failure: catch AgentExecutionError, log to state["errors"],
                       return partial update so pipeline continues
        """
        print(f"\n[{self.agent_name}] Starting...")

        # ── Step 1: RAG retrieval ──────────────────────────────
        # _get_global_retriever() returns the module-level singleton.
        # First agent call creates it (planner).
        # All 5 subsequent agents reuse the same instance.
        #
        # get_agent_query() builds a query appropriate for this agent:
        #   architecture → "software architecture design patterns scalability"
        #   database     → "database schema design indexing normalisation"
        #   api_design   → "REST API design authentication rate limiting"
        #
        # get_context() embeds the query, searches Qdrant for top-k
        # nearest neighbours, formats results as a readable string.
        try:
            retriever = _get_global_retriever()
            query = retriever.get_agent_query(self.agent_name, state)
            rag_context = retriever.get_context(query)

            if rag_context:
                print(
                    f"  [{self.agent_name}] RAG: retrieved "
                    f"{len(rag_context)} chars of context"
                )
            else:
                print(f"  [{self.agent_name}] RAG: no context retrieved")

        except Exception as e:
            # RAG failure must NEVER crash the pipeline.
            # Agent continues without context — output quality
            # degrades slightly but the pipeline completes.
            print(f"  [{self.agent_name}] RAG failed (continuing without): {e}")
            rag_context = ""

        # ── Steps 2-6: prompt → LLM → validate → state update ─
        try:
            # Step 2: build the full prompt
            prompt = self._build_prompt(state, rag_context)

            # Step 3: LLM call with retry + Pydantic validation
            validated_output, metrics = self._run_agent(state, prompt)

            # Step 4: record metrics for load testing layer
            # list() creates a copy — we don't mutate the state dict directly
            current_metrics = list(state.get("agent_metrics") or [])
            current_metrics.append(metrics)

            # Step 5: record completion
            completed = list(state.get("completed_agents") or [])
            completed.append(self.agent_name)

            # Step 6: build and return state updates
            updates = {
                "completed_agents": completed,
                "agent_metrics":    current_metrics,
            }

            # Add the agent-specific output key
            # e.g. {"requirements": Requirements(...)}
            # e.g. {"architecture": Architecture(...)}
            updates.update(self._get_state_update(validated_output))

            print(f"[{self.agent_name}] Complete.")
            return updates

        except AgentExecutionError as e:
            # Agent failed all retries.
            # Log the error into state and return — pipeline continues
            # with remaining agents using whatever state exists so far.
            errors = list(state.get("errors") or [])
            errors.append(str(e))
            print(f"[{self.agent_name}] FAILED after all retries: {e}")
            return {"errors": errors}