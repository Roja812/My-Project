from .llm_client import LLMClient
from typing import List, Dict, Any

class AnswerGenerator:
    """Generates context-bound answers."""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        
    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]]) -> str:
        """
        Generate answer based strictly on context.
        """
        if not context_chunks:
            return "Information not available in the notes."
            
        # Build Context String
        context_str = ""
        for i, item in enumerate(context_chunks):
            chunk_text = item['chunk']['text']
            context_str += f"[Source {i+1}]: {chunk_text}\n\n"
            
        # Construct Prompt
        system_prompt = """You are a helpful and strict academic assistant. 
        Your goal is to answer the user's question ONLY using the provided context. 
        - If the information is not in the context, clearly state: "Information not available in the notes."
        - Do not use outside knowledge.
        - Cite sources using [Source X] format.
        """
        
        user_prompt = f"""
        Context:
        {context_str}
        
        Question: {question}
        
        Answer:
        """
        
        # Generate
        response = self.llm.generate(user_prompt, system_prompt=system_prompt)
        
        # Basic Hallucination Check (Heuristic: "Information not available")
        # In a real system, we'd use a second LLM pass or logit bias.
        # Here we rely on the strong instruction and low temperature.
        
        return response
