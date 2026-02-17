import os
import google.generativeai as genai
from groq import Groq
from openai import OpenAI
from ..utils.config import config

class LLMClient:
    """Unified client for different LLM providers."""
    
    def __init__(self):
        self.model = config.LLM_MODEL
        self.provider = self._determine_provider(self.model)
        self._setup_client()
        
    def _determine_provider(self, model: str) -> str:
        model = model.lower()
        if "gpt" in model:
            return "openai"
        elif "gemini" in model:
            return "google"
        elif "llama" in model or "mixtral" in model or "gemma" in model:
            return "groq"
        return "unknown"
        
    def _setup_client(self):
        if self.provider == "openai":
            self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        elif self.provider == "groq":
            self.client = Groq(api_key=config.GROQ_API_KEY)
        elif self.provider == "google":
            genai.configure(api_key=config.GOOGLE_API_KEY)
            self.client = genai.GenerativeModel(self.model)
            
    def generate(self, prompt: str, system_prompt: str = None) -> str:
        """Generate text from the LLM."""
        try:
            if self.provider == "openai":
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1
                )
                return response.choices[0].message.content
                
            elif self.provider == "groq":
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.1
                )
                return response.choices[0].message.content
                
            elif self.provider == "google":
                # Gemini often takes system prompt a bit differently or just in context
                # For simplicity, prepend system prompt
                full_prompt = prompt
                if system_prompt:
                    full_prompt = f"System: {system_prompt}\n\nUser: {prompt}"
                    
                response = self.client.generate_content(full_prompt)
                return response.text
                
        except Exception as e:
            return f"Error generating response: {e}"
