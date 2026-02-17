from ..storage.vector_store import VectorStore
from ..embeddings.embedding_manager import EmbeddingManager
from typing import List, Dict, Any

class SearchEngine:
    """Semantic search engine."""
    
    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Perform semantic search."""
        # 1. Embed query
        query_emb = self.embedding_manager.embed_query(query)
        
        # 2. Retrieve from vector store
        results = self.vector_store.similarity_search(query_emb, k=k)
        
        return results
