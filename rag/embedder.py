# rag/embedder.py

"""
Text embedding using BAAI/bge-base-en-v1.5.

This model converts text into 768-dimensional vectors.
Semantically similar texts produce similar vectors.
That similarity is what makes RAG retrieval work.

Why BAAI/bge-base-en-v1.5:
  - Open source, runs on CPU (no GPU needed)
  - 768 dimensions — good quality, reasonable memory
  - Consistently top-ranked on MTEB retrieval benchmarks
  - Used in production RAG systems at scale
  - "bge" = BAAI General Embedding
"""

from sentence_transformers import SentenceTransformer
from config import config


class Embedder:
    """
    Wraps SentenceTransformer for text embedding.

    Why a class instead of a function?
    The SentenceTransformer model is ~140MB loaded into memory.
    We load it once on instantiation and reuse it for all
    embedding calls. A module-level function would reload
    on every call — or require ugly global state.

    The Embedder is instantiated once in retriever.py
    and reused across all agent calls.
    """

    def __init__(self):
        print("  Loading BAAI/bge-base-en-v1.5 embedding model...")
        print("  (First run downloads ~140MB — subsequent runs use cache)")

        # SentenceTransformer handles download, caching, and inference.
        # model_name_or_path: HuggingFace model ID
        # device: "cpu" works fine for our use case
        #   — we're embedding short text chunks, not images
        # cache_folder: where the downloaded model is stored locally
        self.model = SentenceTransformer(
            config.embedding_model,
            device="cpu",
        )

        # Verify the output dimension matches Qdrant collection config
        # This catches mismatches early instead of at ingest time
        test_vector = self.model.encode("test")
        actual_dim = len(test_vector)

        if actual_dim != config.embedding_dimension:
            raise ValueError(
                f"Embedding model produces {actual_dim}-dim vectors "
                f"but config expects {config.embedding_dimension}. "
                f"Update config.embedding_dimension to {actual_dim}."
            )

        print(f"  Embedding model loaded. Output dimension: {actual_dim}")

    def embed(self, text: str) -> list[float]:
        """
        Convert a single text string to a vector.

        normalize_embeddings=True:
          Ensures all vectors have unit length (L2 norm = 1).
          With unit vectors, cosine similarity = dot product.
          Qdrant uses dot product internally — this makes
          similarity scores directly interpretable as
          cosine similarity values between 0 and 1.

        Returns: list of 768 floats
        """
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Convert multiple texts to vectors in one batch call.

        Much faster than calling embed() in a loop because
        the transformer processes all texts in parallel
        within a single forward pass.

        Used during knowledge base ingestion where we
        embed hundreds of chunks at once.

        batch_size=32: process 32 texts at a time.
        Larger batches use more RAM but are faster.
        32 is a safe default for CPU inference.
        """
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=True,
        )
        return [v.tolist() for v in vectors]