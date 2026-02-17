import numpy as np
import pickle
import os
from typing import List, Dict, Any

class VectorStore:
    """Simple in-memory vector store using Numpy."""
    
    def __init__(self, persist_path: str = "vector_db.pkl"):
        self.chunks = []
        self.embeddings = None
        self.persist_path = persist_path
        
    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray):
        """Add chunks and their embeddings."""
        self.chunks.extend(chunks)
        
        if self.embeddings is None:
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings])
            
    def similarity_search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """Find top-k similar chunks."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []
            
        # Cosine similarity: (A . B) / (|A| * |B|)
        # Assuming embeddings are normalized
        scores = np.dot(self.embeddings, query_embedding)
        
        # Get top k indices
        top_k_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_k_indices:
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx])
            })
            
        return results
    
    def clear(self):
        self.chunks = []
        self.embeddings = None
