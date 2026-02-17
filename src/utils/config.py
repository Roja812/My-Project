import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Configuration provider"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    # Models
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
    
    # Settings
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 150
    TOP_K_RESULTS = 5
    STRICT_MODE = True
    
    @classmethod
    def validate(cls):
        """Check for critical missing configuration"""
        if not any([cls.OPENAI_API_KEY, cls.GROQ_API_KEY, cls.GOOGLE_API_KEY]):
            print("⚠️ Warning: No API keys found in .env. LLM features may fail.")

config = Config()
