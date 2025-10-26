#!/usr/bin/env python3
"""
Agent implementations for the Agentic RAG system.
"""

import os
import pickle
import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Dict, Any
from utils import local_llm

class PlannerAgent:
    """
    Agent responsible for decomposing user queries into sub-queries.
    """
    
    def __init__(self):
        self.name = "PlannerAgent"
    
    def plan(self, query: str) -> List[str]:
        """
        Decompose a user query into 2-3 sub-queries for better retrieval.
        
        Args:
            query: The main user query
            
        Returns:
            List of sub-queries
        """
        prompt = f"""You are a query planner for a retrieval system. Given a user's question, break it down into 2-3 specific sub-questions that would help gather comprehensive information to answer the main question.

Main question: "{query}"

Please provide 2-3 sub-questions that would help answer this main question. Each sub-question should be specific and focused. Format your response as a numbered list:

1. [first sub-question]
2. [second sub-question]
3. [third sub-question] (if needed)

Keep sub-questions concise and directly related to the main question."""

        response = local_llm(prompt)
        
        # Parse the numbered list response
        sub_queries = []
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            if line and (line.startswith('1.') or line.startswith('2.') or line.startswith('3.')):
                # Extract text after the number and period
                sub_query = line[2:].strip()
                if sub_query:
                    sub_queries.append(sub_query)
        
        # Fallback: if parsing failed, use the original query
        if not sub_queries:
            sub_queries = [query]
        
        return sub_queries


class RetrieverAgent:
    """
    Agent responsible for retrieving relevant passages using FAISS + TF-IDF.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.name = "RetrieverAgent"
        self.data_dir = data_dir
        self.index = None
        self.texts = None
        self.metadata = None
        self.vectorizer = None
        self._load_data()
    
    def _load_data(self):
        """Load the FAISS index, texts, metadata, and vectorizer."""
        try:
            # Load FAISS index
            index_path = os.path.join(self.data_dir, "embeddings.faiss")
            self.index = faiss.read_index(index_path)
            
            # Load texts
            texts_path = os.path.join(self.data_dir, "texts.pkl")
            with open(texts_path, "rb") as f:
                self.texts = pickle.load(f)
            
            # Load metadata
            metadata_path = os.path.join(self.data_dir, "metadata.pkl")
            with open(metadata_path, "rb") as f:
                self.metadata = pickle.load(f)
            
            # Load TF-IDF vectorizer
            vectorizer_path = os.path.join(self.data_dir, "vectorizer.pkl")
            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
            
            print(f"Loaded {self.index.ntotal} documents for retrieval")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load retrieval data: {e}. Please run ingest.py first.")
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-k most relevant passages for a query.
        
        Args:
            query: The search query
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries containing text, metadata, and scores
        """
        if self.index is None or self.vectorizer is None:
            raise RuntimeError("Retrieval data not loaded")
        
        # Create TF-IDF embedding for the query
        query_embedding = self.vectorizer.transform([query]).toarray().astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search the index
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:  # Valid index
                result = {
                    "text": self.texts[idx],
                    "metadata": self.metadata[idx],
                    "score": float(score),
                    "rank": i + 1
                }
                results.append(result)
        
        return results


class SynthesizerAgent:
    """
    Agent responsible for synthesizing retrieved information into coherent answers.
    """
    
    def __init__(self):
        self.name = "SynthesizerAgent"
    
    def synthesize(self, query: str, retrieved_contexts: List[Dict[str, Any]]) -> str:
        """
        Synthesize retrieved contexts into a coherent answer.
        
        Args:
            query: The original user query
            retrieved_contexts: List of retrieved context dictionaries
            
        Returns:
            Synthesized answer as a string
        """
        if not retrieved_contexts:
            return "I couldn't find any relevant information to answer your question."
        
        # Prepare context text
        context_texts = []
        for i, ctx in enumerate(retrieved_contexts, 1):
            text_snippet = ctx["text"][:500]  # Limit context length
            context_texts.append(f"[Context {i}]: {text_snippet}")
        
        contexts_str = "\n\n".join(context_texts)
        
        prompt = f"""You are an expert assistant that provides accurate, comprehensive answers based on the given context. Use the provided context information to answer the user's question.

Question: {query}

Context Information:
{contexts_str}

Instructions:
1. Answer the question directly and comprehensively based on the provided context
2. If the context doesn't contain enough information, say so clearly
3. Do not make up information not present in the context
4. Synthesize information from multiple contexts when relevant
5. Keep your answer focused and concise

Answer:"""

        response = local_llm(prompt)
        return response