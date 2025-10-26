#!/usr/bin/env python3
"""
Main orchestrator for the Agentic RAG system.
"""

import sys
from typing import List
from agents import PlannerAgent, RetrieverAgent, SynthesizerAgent

class AgenticRAG:
    """
    Main orchestrator that coordinates the three agents to answer user queries.
    """
    
    def __init__(self, data_dir: str = "data"):
        """Initialize the Agentic RAG system with all agents."""
        print("Initializing Agentic RAG system...")
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent(data_dir)
        self.synthesizer = SynthesizerAgent()
        print("All agents initialized successfully!")
    
    def answer_query(self, query: str, top_k_per_subquery: int = 3) -> str:
        """
        Process a user query through the complete Agentic RAG pipeline.
        
        Args:
            query: The user's question
            top_k_per_subquery: Number of documents to retrieve per sub-query
            
        Returns:
            The final synthesized answer
        """
        print(f"\nProcessing query: '{query}'\n")
        
        # Step 1: Planning - Decompose query into sub-queries
        print("Step 1: Planning...")
        sub_queries = self.planner.plan(query)
        print(f"Generated {len(sub_queries)} sub-queries:")
        for i, sq in enumerate(sub_queries, 1):
            print(f"  {i}. {sq}")
        
        # Step 2: Retrieval - Get relevant contexts for each sub-query
        print(f"\nStep 2: Retrieval...")
        all_contexts = []
        
        for i, sub_query in enumerate(sub_queries, 1):
            print(f"  Retrieving for sub-query {i}: '{sub_query}'")
            contexts = self.retriever.retrieve(sub_query, top_k_per_subquery)
            all_contexts.extend(contexts)
            print(f"    Found {len(contexts)} relevant documents")
        
        # Remove duplicates based on text content and sort by score
        unique_contexts = {}
        for ctx in all_contexts:
            text_key = ctx["text"][:100]  # Use first 100 chars as key
            if text_key not in unique_contexts or ctx["score"] > unique_contexts[text_key]["score"]:
                unique_contexts[text_key] = ctx
        
        final_contexts = sorted(unique_contexts.values(), key=lambda x: x["score"], reverse=True)
        print(f"  Total unique contexts: {len(final_contexts)}")
        
        # Step 3: Synthesis - Generate final answer
        print(f"\nStep 3: Synthesis...")
        answer = self.synthesizer.synthesize(query, final_contexts)
        
        return answer

def main():
    """Main entry point for the Agentic RAG system."""
    if len(sys.argv) != 2:
        print("Usage: python main.py \"your question here\"")
        print("Example: python main.py \"What is machine learning?\"")
        sys.exit(1)
    
    query = sys.argv[1]
    
    try:
        # Initialize the Agentic RAG system
        rag_system = AgenticRAG()
        
        # Process the query
        answer = rag_system.answer_query(query)
        
        # Display the final answer
        print(f"\n" + "="*60)
        print("FINAL ANSWER:")
        print("="*60)
        print(answer)
        print("="*60)
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nMake sure to:")
        print("1. Run 'python ingest.py' first to create the knowledge base")
        print("2. Install required packages: pip install -r requirements.txt")
        print("3. Ensure Ollama is running with the mistral model")
        sys.exit(1)

if __name__ == "__main__":
    main()