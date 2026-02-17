import sys
import os

# Ensure current dir is in path
sys.path.append(os.getcwd())

print("Testing imports...")
try:
    from src.processing.text_chunker import TextChunker
    print("Chunker OK")
    from src.storage.vector_store import VectorStore
    print("VectorStore OK")
    from src.embeddings.embedding_manager import EmbeddingManager
    print("EmbeddingManager OK")
    from src.retrieval.search_engine import SearchEngine
    print("SearchEngine OK")
    from src.intelligence.llm_client import LLMClient
    print("LLMClient OK")
    from src.intelligence.answer_generator import AnswerGenerator
    print("AnswerGenerator OK")
    
    # Check config
    from src.utils.config import config
    print(f"Config Loaded. Embedding Model: {config.EMBEDDING_MODEL}")
    
    print("All backend modules imported successfully.")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()
