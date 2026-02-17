import re
import nltk
from typing import List, Dict, Any

# Ensure extensions are present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class TextChunker:
    """Intelligent text chunker for academic notes."""
    
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def chunk(self, text: str) -> List[Dict[str, Any]]:
        """
        Chunk text by accumulating paragraphs to fill chunk_size.
        This ensures headers and their following lists stay together.
        """
        chunks = []
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_chunk_text = ""
        current_source_start = 0
        
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
            
            # If paragraph itself is huge, we might need to split it (sentence split)
            # But specific logic: if current + new < limit, combine
            if len(current_chunk_text) + len(para) + 2 <= self.chunk_size:
                if current_chunk_text:
                    current_chunk_text += "\n\n" + para
                else:
                    current_chunk_text = para
                    current_source_start = i
            else:
                # Current chunk is full, save it
                if current_chunk_text:
                    chunks.append({
                        "text": current_chunk_text,
                        "id": f"chunk_{len(chunks)}",
                        "source": "combined_paragraphs"
                    })
                
                # Start new chunk
                # If the new paragraph is huge (larger than chunk size), split it strictly
                if len(para) > self.chunk_size:
                    # Simple sentence splitting for massive paragraphs
                    sentences = nltk.sent_tokenize(para)
                    current_chunk_text = ""
                    for sent in sentences:
                        if len(current_chunk_text) + len(sent) <= self.chunk_size:
                            current_chunk_text += sent + " "
                        else:
                            if current_chunk_text:
                                chunks.append({
                                    "text": current_chunk_text.strip(),
                                    "id": f"chunk_{len(chunks)}",
                                    "source": "split_large_paragraph"
                                })
                            current_chunk_text = sent + " "
                else:
                    current_chunk_text = para
                    
        # Add remaining
        if current_chunk_text:
             chunks.append({
                "text": current_chunk_text,
                "id": f"chunk_{len(chunks)}",
                "source": "combined_paragraphs"
            })
            
        return chunks
