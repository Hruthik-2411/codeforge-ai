# rag/store.py

import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)
from config import config
from rag.embedder import Embedder


class VectorStore:
    """
    Wraps Qdrant client for collection management and search.

    Collection structure:
      Each point = one chunk of text from the knowledge base
      Vector: 768-float embedding of the chunk text
      Payload: {
        "text": the raw chunk text,
        "source": filename the chunk came from,
        "chunk_index": position within the source file
      }
    """

    def __init__(self):
        print("  Connecting to Qdrant...")

        qdrant_api_key = config.qdrant_api_key if config.qdrant_api_key else None

        self.client = QdrantClient(
            url=config.qdrant_url,
            api_key=qdrant_api_key,
            timeout=30,
        )

        self.embedder = Embedder()
        self.collection_name = config.qdrant_collection
        self._ensure_collection()

    def _ensure_collection(self):
        """
        Create the Qdrant collection if it doesn't exist.
        Safe to call repeatedly — checks existence first.
        """
        existing = [c.name for c in self.client.get_collections().collections]

        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=config.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            print(f"  Created Qdrant collection: {self.collection_name}")
        else:
            count = self.client.count(self.collection_name).count
            print(f"  Qdrant collection '{self.collection_name}' exists ({count} points)")

    def ingest_documents(self, docs_dir: str) -> int:
        """
        Read all .txt files in docs_dir, chunk by paragraph, embed, store.

        Chunking strategy: split at double newline (paragraph boundaries).
        Skip chunks under 50 chars — too short to be useful.

        Returns: total number of chunks stored.
        """
        all_chunks = []
        all_metadata = []

        for filename in sorted(os.listdir(docs_dir)):
            if not filename.endswith(".txt"):
                continue

            filepath = os.path.join(docs_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            paragraphs = [p.strip() for p in content.split("\n\n")]
            chunks = [p for p in paragraphs if len(p) >= 50]

            print(f"  {filename}: {len(chunks)} chunks")

            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    "source": filename,
                    "chunk_index": i,
                    "text": chunk,
                })

        if not all_chunks:
            print("  No chunks found. Check docs_dir path.")
            return 0

        print(f"\n  Embedding {len(all_chunks)} chunks (batch processing)...")

        vectors = self.embedder.embed_batch(all_chunks)

        points = [
            PointStruct(
                id=i,
                vector=vectors[i],
                payload=all_metadata[i],
            )
            for i in range(len(all_chunks))
        ]

        # Upload in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )

        total = len(all_chunks)
        print(f"  Stored {total} chunks in Qdrant collection '{self.collection_name}'")
        return total

    def search(self, query_text: str, top_k: int = None) -> list[dict]:
        """
        Find the most relevant chunks for a given query text.

        qdrant-client v1.7+ uses query_points() instead of search().
        We try query_points() first, fall back for older versions.

        Returns list of dicts: [{"text": str, "source": str, "score": float}]
        Sorted by relevance score descending.
        """
        if top_k is None:
            top_k = config.rag_top_k

        # Embed the query using the same model used at ingest time.
        # CRITICAL: must use the same model for query and documents.
        # Different models produce incompatible vector spaces.
        query_vector = self.embedder.embed(query_text)

        # Try new API (qdrant-client >= 1.7.0)
        try:
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            ).points

            return [
                {
                    "text": r.payload.get("text", ""),
                    "source": r.payload.get("source", ""),
                    "score": round(r.score, 4),
                }
                for r in results
            ]

        except AttributeError:
            # Fall back to old API (qdrant-client < 1.7.0)
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
            )

            return [
                {
                    "text": r.payload.get("text", ""),
                    "source": r.payload.get("source", ""),
                    "score": round(r.score, 4),
                }
                for r in results
            ]

    def collection_count(self) -> int:
        """Return total number of points in the collection."""
        return self.client.count(self.collection_name).count

    def clear_collection(self):
        """Delete and recreate the collection. Use for re-ingestion."""
        self.client.delete_collection(self.collection_name)
        self._ensure_collection()
        print(f"  Collection '{self.collection_name}' cleared and recreated.")