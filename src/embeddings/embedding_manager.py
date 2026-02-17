from sentence_transformers import SentenceTransformer
import numpy as np
from ..utils.config import config

class EmbeddingManager:
    """Manages text embeddings using SentenceTransformers."""
    
    def __init__(self):
        self.model_name = config.EMBEDDING_MODEL
        print(f"Loading embedding model: {self.model_name}...")
        try:
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Failed to load model: {e}")
            raise
            
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts."""
        if not texts:
            return np.array([])
        return self.model.encode(texts, normalize_embeddings=True)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query."""
        return self.model.encode([query], normalize_embeddings=True)[0]
