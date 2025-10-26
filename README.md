# Agentic RAG System

A minimal but functional Agentic Retrieval-Augmented Generation (RAG) system that uses the Hugging Face dataset `rag-mini-wikipedia` as its knowledge base.

## Architecture

The system consists of three key agents:

1. **PlannerAgent**: Decomposes user queries into 2-3 sub-queries for better information retrieval
2. **RetrieverAgent**: Uses FAISS + SentenceTransformer embeddings to retrieve relevant passages
3. **SynthesizerAgent**: Summarizes and synthesizes results into a coherent final answer using a local LLM

## Features

- **Fully Local**: No cloud dependencies, runs entirely on your machine
- **Agent-Based**: Modular architecture with specialized agents
- **Efficient Retrieval**: FAISS vector search with sentence transformers
- **Local LLM**: Uses Ollama for reasoning and text generation
- **Wikipedia Knowledge**: Built on the rag-mini-wikipedia dataset

## Prerequisites

1. **Python 3.8+**
2. **Ollama**: Install from [https://ollama.ai](https://ollama.ai)
3. **Llama 3.2 Model**: After installing Ollama, run:
   ```bash
   ollama pull llama3.2:3b
   ```

## Installation

1. Clone or download this repository
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Setup

### Step 1: Create the Knowledge Base

Run the ingestion script to download the Wikipedia dataset and create embeddings:

```bash
python ingest.py
```

This will:
- Download the `rag-datasets/rag-mini-wikipedia` dataset from Hugging Face
- Create embeddings using TF-IDF vectorization (no PyTorch required)
- Build a FAISS index and save it to `data/embeddings.faiss`
- Save texts and metadata to `data/` directory

**Note**: This process may take 10-15 minutes depending on your hardware.

### Step 2: Start Ollama Service

Make sure Ollama is running in the background:

```bash
# On Windows/Mac/Linux
ollama serve
```

Verify the llama3.2:3b model is available:
```bash
ollama list
```

## Usage

Run the Agentic RAG system with your question:

```bash
python main.py "What is machine learning?"
```

### Example Queries

```bash
python main.py "How does photosynthesis work?"
python main.py "What are the causes of climate change?"
python main.py "Explain quantum computing"
python main.py "What is the history of artificial intelligence?"
```

## System Workflow

1. **Planning**: The PlannerAgent breaks down your query into focused sub-questions
2. **Retrieval**: The RetrieverAgent searches the FAISS index for relevant Wikipedia passages
3. **Synthesis**: The SynthesizerAgent combines all retrieved information into a coherent answer

## File Structure

```
agentic-rag/
├── main.py              # Main orchestrator and CLI entry point
├── ingest.py            # Data ingestion and embedding creation
├── agents.py            # Implementation of the three agents
├── utils.py             # Utility functions (LLM interface)
├── requirements.txt     # Python dependencies
├── data/               # Generated data directory
│   ├── embeddings.faiss # FAISS vector index
│   ├── texts.pkl       # Document texts
│   └── metadata.pkl    # Document metadata
└── README.md           # This file
```

## Configuration

You can modify the following parameters in the code:

- **Embedding Approach**: Currently uses TF-IDF vectorization (no PyTorch required)
- **LLM Model**: Change `llama3.2:3b` to another Ollama model in `utils.py`
- **Retrieval Count**: Modify `top_k_per_subquery` in `main.py`
- **Context Length**: Adjust text snippet length in `SynthesizerAgent`

## Troubleshooting

### Common Issues

1. **"Import could not be resolved" errors**: 
   - Install requirements: `pip install -r requirements.txt`

2. **"Failed to load retrieval data" error**:
   - Run `python ingest.py` first to create the knowledge base

3. **"Error calling local LLM" error**:
   - Ensure Ollama is running: `ollama serve`
   - Verify llama3.2:3b model is installed: `ollama pull llama3.2:3b`

4. **Slow performance**:
   - The first run may be slower as models are loaded
   - Subsequent queries should be faster

### Performance Tips

- The system works best with specific, factual questions
- Very broad queries may return generic answers
- The system has access to Wikipedia knowledge up to the dataset's creation date

## License

This project is for educational and research purposes. Please respect the licenses of the underlying models and datasets used.