#!/usr/bin/env python3
"""
Utility functions for the Agentic RAG system.
"""

import ollama

def local_llm(prompt: str, model: str = "llama3.2:3b") -> str:
    """
    Standardized interface to local LLM via Ollama.
    
    Args:
        prompt: The input prompt for the LLM
        model: The model name to use (default: llama3.2:3b)
    
    Returns:
        The LLM response as a string
    """
    try:
        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )
        return response['message']['content'].strip()
    except Exception as e:
        print(f"Error calling local LLM: {e}")
        return f"Error: Could not get response from {model} model. Please ensure Ollama is running and the model is available."