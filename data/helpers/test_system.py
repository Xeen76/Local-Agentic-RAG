#!/usr/bin/env python3
"""
Simple test script to verify the Agentic RAG system works correctly.
"""

import os
import sys

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    try:
        import datasets
        import faiss
        import sentence_transformers
        import transformers
        import torch
        import numpy
        import ollama
        import tqdm
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def test_ollama():
    """Test that Ollama is accessible and llama3.2:3b model is available."""
    print("\nTesting Ollama connection...")
    try:
        import ollama
        # Try to list models
        models = ollama.list()
        model_names = [model['name'] for model in models['models']]
        
        if 'llama3.2:3b' in model_names or any('llama3.2' in name for name in model_names):
            print("✅ Ollama is running and llama3.2:3b model is available")
            return True
        else:
            print("❌ Llama3.2:3b model not found")
            print("Please run: ollama pull llama3.2:3b")
            return False
            
    except Exception as e:
        print(f"❌ Ollama connection failed: {e}")
        print("Please ensure Ollama is running: ollama serve")
        return False

def test_data_exists():
    """Test if the ingested data exists."""
    print("\nTesting for ingested data...")
    data_dir = "data"
    required_files = ["embeddings.faiss", "texts.pkl", "metadata.pkl"]
    
    if not os.path.exists(data_dir):
        print("❌ Data directory doesn't exist")
        print("Please run: python ingest.py")
        return False
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(data_dir, file)):
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing data files: {missing_files}")
        print("Please run: python ingest.py")
        return False
    else:
        print("✅ All required data files exist")
        return True

def test_basic_functionality():
    """Test basic functionality of the agents."""
    print("\nTesting basic agent functionality...")
    try:
        from agents import PlannerAgent, RetrieverAgent, SynthesizerAgent
        
        # Test PlannerAgent
        planner = PlannerAgent()
        sub_queries = planner.plan("What is machine learning?")
        if sub_queries and len(sub_queries) > 0:
            print("✅ PlannerAgent working")
        else:
            print("❌ PlannerAgent failed")
            return False
        
        # Test RetrieverAgent
        retriever = RetrieverAgent()
        results = retriever.retrieve("machine learning", top_k=2)
        if results and len(results) > 0:
            print("✅ RetrieverAgent working")
        else:
            print("❌ RetrieverAgent failed")
            return False
        
        # Test SynthesizerAgent
        synthesizer = SynthesizerAgent()
        answer = synthesizer.synthesize("What is AI?", results[:1])
        if answer and len(answer) > 10:
            print("✅ SynthesizerAgent working")
        else:
            print("❌ SynthesizerAgent failed")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Agent functionality test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Running Agentic RAG System Tests")
    print("=" * 40)
    
    tests = [
        test_imports,
        test_ollama,
        test_data_exists,
        test_basic_functionality
    ]
    
    passed = 0
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 40)
    print(f"Test Results: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! The system is ready to use.")
        print("Try running: python main.py \"What is machine learning?\"")
    else:
        print("❌ Some tests failed. Please check the issues above.")
        
    return passed == len(tests)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)