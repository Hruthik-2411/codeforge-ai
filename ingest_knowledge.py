# ingest_knowledge.py
# Run once to populate Qdrant with knowledge base documents.
# python ingest_knowledge.py

from rag.store import VectorStore
from config import config
import os

print("CodeForge AI — Knowledge Base Ingestion")
print("="*50)
print(f"Knowledge base directory: {config.knowledge_base_dir}")
print(f"Qdrant collection: {config.qdrant_collection}")
print()

# Check docs directory exists and has files
docs_dir = config.knowledge_base_dir
if not os.path.exists(docs_dir):
    print(f"ERROR: Directory not found: {docs_dir}")
    print("Create knowledge_base/docs/ and add .txt files.")
    exit(1)

txt_files = [f for f in os.listdir(docs_dir) if f.endswith(".txt")]
if not txt_files:
    print(f"ERROR: No .txt files found in {docs_dir}")
    exit(1)

print(f"Found {len(txt_files)} knowledge files:")
for f in txt_files:
    path = os.path.join(docs_dir, f)
    size = os.path.getsize(path)
    print(f"  {f} ({size} bytes)")
print()

# Initialise store and ingest
store = VectorStore()

# Optional: clear existing collection before re-ingesting
# Uncomment if you want to start fresh:
# store.clear_collection()

print("\nIngesting documents...")
total_chunks = store.ingest_documents(docs_dir)

print(f"\nIngestion complete.")
print(f"Total chunks stored: {total_chunks}")
print(f"Collection size: {store.collection_count()} points")
print("\nRAG is ready. Run 'python pipeline.py' to use it.")