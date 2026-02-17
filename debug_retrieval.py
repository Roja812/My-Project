import sys
import os
import numpy as np

# Adjust path
project_root = os.path.join(os.getcwd(), "Academic_Intelligence_V2")
sys.path.append(project_root)
print(f"Added path: {project_root}")

from src.processing.text_chunker import TextChunker
from src.embeddings.embedding_manager import EmbeddingManager
from src.storage.vector_store import VectorStore
from src.retrieval.search_engine import SearchEngine
from src.utils.config import config

def debug_pipeline():
    print("--- Starting Retrieval Pipeline Debug ---")
    
    # 0. Sample Text
    text = """
    Artificial Intelligence (AI) is the simulation of human intelligence processes by machines.
    These processes include learning, reasoning, and self-correction.
    
    Machine Learning is a subset of AI. Deep Learning is a subset of Machine Learning.
    """
    print(f"Input Text Length: {len(text)}")
    
    # 1. Chunking
    print("\n1. Testing Chunker...")
    chunker = TextChunker()
    chunks = chunker.chunk(text)
    print(f"Generated {len(chunks)} chunks.")
    for i, c in enumerate(chunks):
        print(f"  Chunk {i}: {c['text'][:50]}...")
        
    if not chunks:
        print("❌ Chunker failed to produce chunks.")
        return

    # 2. Embeddings
    print("\n2. Testing Embedding Manager...")
    embedder = EmbeddingManager()
    texts = [c["text"] for c in chunks]
    embeddings = embedder.embed_texts(texts)
    print(f"Generated embeddings shape: {embeddings.shape}")
    
    if embeddings.shape[0] == 0:
        print("❌ Embedding generation failed.")
        return
        
    # Check for zero vectors
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"Embedding norms (should be close to 1): {norms}")
    
    # 3. Vector Store
    print("\n3. Testing Vector Store...")
    store = VectorStore()
    store.add_documents(chunks, embeddings)
    print(f"Stored {len(store.chunks)} documents.")
    
    # 4. Search
    print("\n4. Testing Search...")
    search_engine = SearchEngine(store, embedder)
    query = "What is Artificial Intelligence?"
    print(f"Query: {query}")
    
    results = search_engine.search(query)
    print(f"Found {len(results)} results.")
    
    for i, res in enumerate(results):
        print(f"  Result {i} (Score: {res['score']:.4f}): {res['chunk']['text'][:50]}...")
        
    if not results:
        print("❌ Search returned no results.")
    else:
        print("✅ Pipeline seems functional on small text.")

if __name__ == "__main__":
    debug_pipeline()
