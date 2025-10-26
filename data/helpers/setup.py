#!/usr/bin/env python3
"""
Setup script for the Agentic RAG system.
Automates the installation and setup process.
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} is not supported")
        print("Please install Python 3.8 or higher")
        return False

def install_requirements():
    """Install Python requirements."""
    return run_command("pip install -r requirements.txt", "Installing Python packages")

def check_ollama():
    """Check if Ollama is installed."""
    try:
        result = subprocess.run("ollama --version", shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Ollama is installed")
            return True
        else:
            print("❌ Ollama not found")
            return False
    except Exception:
        print("❌ Ollama not found")
        return False

def pull_llama_model():
    """Pull the llama3.2:3b model for Ollama."""
    return run_command("ollama pull llama3.2:3b", "Pulling llama3.2:3b model")

def run_ingestion():
    """Run the data ingestion script."""
    return run_command("python ingest.py", "Running data ingestion")

def main():
    """Main setup process."""
    print("Agentic RAG System Setup")
    print("=" * 30)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install requirements
    if not install_requirements():
        print("Failed to install requirements. Please run manually: pip install -r requirements.txt")
        sys.exit(1)
    
    # Check Ollama
    if not check_ollama():
        print("\nOllama is not installed. Please:")
        print("1. Visit https://ollama.ai")
        print("2. Download and install Ollama")
        print("3. Run this setup script again")
        sys.exit(1)
    
    # Pull llama3.2:3b model
    if not pull_llama_model():
        print("Failed to pull llama3.2:3b model. Please run manually: ollama pull llama3.2:3b")
        sys.exit(1)
    
    # Run data ingestion
    print(f"\n{'='*50}")
    print("Starting data ingestion (this may take 10-15 minutes)...")
    print(f"{'='*50}")
    
    if not run_ingestion():
        print("Data ingestion failed. Please run manually: python ingest.py")
        sys.exit(1)
    
    print(f"\n{'='*50}")
    print("🎉 Setup completed successfully!")
    print("="*50)
    print("\nYou can now use the Agentic RAG system:")
    print('python main.py "What is machine learning?"')
    print("\nOr run the test suite:")
    print("python test_system.py")

if __name__ == "__main__":
    main()