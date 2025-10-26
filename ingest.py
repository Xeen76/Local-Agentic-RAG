#!/usr/bin/env python3
"""
Data ingestion script for the Agentic RAG system.

This script builds the artifacts expected by `RetrieverAgent` in `agents.py`:
  - data/embeddings.faiss  (FAISS index over L2‑normalized TF‑IDF vectors)
  - data/texts.pkl         (List[str] of raw document texts)
  - data/metadata.pkl      (List[dict] with at least id / optional title / length)
  - data/vectorizer.pkl    (Fitted sklearn TfidfVectorizer)

Default dataset: `rag-datasets/rag-mini-wikipedia` (Hugging Face Hub).
If the dataset cannot be downloaded (e.g. no internet or missing `datasets` lib),
we fall back to a tiny hard‑coded sample so the pipeline still works.

Cosine similarity retrieval strategy:
  - We build a FAISS IndexFlatIP (inner product) over L2‑normalized vectors.
  - At query time the Retriever also L2‑normalizes the query vector; inner product == cosine.

Usage examples (PowerShell):
  python ingest.py                             # full default dataset (may take time)
  python ingest.py --max-docs 5000             # limit number of docs for speed
  python ingest.py --max-docs 2000 --min-chars 200
  python ingest.py --max-features 50000 --ngram 1 2

Key arguments:
  --data-dir       Directory to write artifacts (default: data)
  --max-docs       Limit number of documents processed
  --min-chars      Skip documents shorter than this (default 100)
  --max-features   Cap TF-IDF vocabulary size (default 80000)
  --ngram          1 or "1 2" for unigrams / bigrams
  --lowercase      Force lowercasing (default True)
  --dataset        Hugging Face dataset path (default rag-datasets/rag-mini-wikipedia)
  --split          Dataset split (default train)
  --text-field     Field name containing text (default text)
  --title-field    Optional title field (default title)
  --dry-run        Do everything except writing artifacts

NOTE: The real rag-mini-wikipedia dataset can still be fairly large. Use --max-docs
for experimentation.
"""
from __future__ import annotations

import argparse
import os
import sys
import pickle
import math
from typing import List, Dict, Optional, Tuple

# Lazy imports guarded for graceful fallback
try:
    import faiss  # type: ignore
except ImportError as e:
    faiss = None  # type: ignore

try:
    from datasets import load_dataset  # type: ignore
except ImportError:
    load_dataset = None  # type: ignore

try:
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
except ImportError:
    TfidfVectorizer = None  # type: ignore

try:
    from tqdm import tqdm  # type: ignore
except ImportError:
    def tqdm(x, **kwargs):
        return x  # fallback no progress bar

#############################################
# Fallback tiny dataset
#############################################
FALLBACK_TEXTS = [
    "Machine learning is a field of artificial intelligence that uses statistical techniques to give computer systems the ability to learn from data.",
    "Artificial intelligence encompasses machine learning, knowledge representation, reasoning, and natural language processing.",
    "Quantum computing uses principles of quantum mechanics such as superposition and entanglement to perform computation.",
    "Photosynthesis is a process used by plants and other organisms to convert light energy into chemical energy.",
    "Climate change refers to long-term shifts in temperatures and weather patterns, mainly due to human activities like burning fossil fuels."
]

#############################################
# Argument parsing
#############################################

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest dataset and build TF-IDF + FAISS index")
    parser.add_argument("--data-dir", default="data", help="Directory to store output artifacts")
    parser.add_argument("--dataset", default="rag-datasets/rag-mini-wikipedia", help="Hugging Face dataset path")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--text-field", default="text", help="Text field name in dataset")
    parser.add_argument("--title-field", default="title", help="Optional title field name (if present)")
    parser.add_argument("--max-docs", type=int, default=None, help="Limit number of documents")
    parser.add_argument("--min-chars", type=int, default=100, help="Minimum character length to keep a document")
    parser.add_argument("--max-features", type=int, default=80000, help="Maximum TF-IDF vocabulary size")
    parser.add_argument("--ngram", nargs="*", default=[1], help='N-gram range. Examples: --ngram 1 2 for unigrams+bigrams')
    parser.add_argument("--lowercase", action="store_true", default=True, help="Lowercase text (default: True)")
    parser.add_argument("--no-lowercase", dest="lowercase", action="store_false", help="Disable lowercasing")
    parser.add_argument("--dry-run", action="store_true", help="Do not write output files")
    parser.add_argument("--chunk-size", type=int, default=5000, help="Docs per batch when converting sparse->dense")
    return parser.parse_args()

#############################################
# Data loading
#############################################

def load_texts(args: argparse.Namespace) -> Tuple[List[str], List[Dict]]:
    """Load texts + metadata either from Hugging Face or fallback.

    Returns:
        texts: list of document strings
        metadata: list of dicts aligned with texts
    """
    texts: List[str] = []
    metadata: List[Dict] = []

    dataset_used = None

    if load_dataset is None:
        print("[WARN] `datasets` library not installed. Using fallback tiny dataset.")
    else:
        try:
            print(f"Loading dataset '{args.dataset}' (split={args.split}) from Hugging Face ...")
            ds = load_dataset(args.dataset, split=args.split)  # type: ignore
            dataset_used = args.dataset
            # Iterate and collect
            for i, rec in enumerate(tqdm(ds)):
                if args.max_docs and i >= args.max_docs:
                    break
                text_val = rec.get(args.text_field) if isinstance(rec, dict) else rec[args.text_field]
                if not isinstance(text_val, str):
                    continue
                if args.lowercase:
                    text_val_proc = text_val.strip().lower()
                else:
                    text_val_proc = text_val.strip()
                if len(text_val_proc) < args.min_chars:
                    continue
                title_val = rec.get(args.title_field) if isinstance(rec, dict) and args.title_field in rec else None
                texts.append(text_val_proc)
                metadata.append({
                    "id": i,
                    "title": title_val,
                    "length": len(text_val_proc)
                })
        except Exception as e:
            print(f"[WARN] Failed to load dataset '{args.dataset}': {e}")
            print("Falling back to small in-memory sample.")

    if not texts:
        # fallback path
        for i, t in enumerate(FALLBACK_TEXTS):
            txt = t.lower() if args.lowercase else t
            if len(txt) >= args.min_chars:
                texts.append(txt)
                metadata.append({"id": i, "title": None, "length": len(txt), "fallback": True})
        dataset_used = "fallback"

    print(f"Loaded {len(texts)} documents (source={dataset_used})")
    if len(texts) == 0:
        raise RuntimeError("No documents loaded. Aborting.")

    return texts, metadata

#############################################
# Vectorization + Index building
#############################################

def build_vectorizer(args: argparse.Namespace) -> 'TfidfVectorizer':  # type: ignore
    if TfidfVectorizer is None:
        raise RuntimeError("scikit-learn is not installed. Please `pip install scikit-learn`. ")
    ngram_vals = [int(x) for x in args.ngram]
    ngram_range = (min(ngram_vals), max(ngram_vals)) if ngram_vals else (1, 1)
    print(f"Building TF-IDF vectorizer (max_features={args.max_features}, ngram_range={ngram_range}) ...")
    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=ngram_range,
        lowercase=False,  # already handled manually if requested
        dtype=float
    )
    return vectorizer

def fit_transform(vectorizer, texts: List[str], args: argparse.Namespace):
    print("Fitting TF-IDF (this may take a while)...")
    X = vectorizer.fit_transform(texts)  # sparse matrix
    print(f"TF-IDF shape: {X.shape} (documents x features)")
    return X


def build_faiss_index(sparse_matrix, args: argparse.Namespace):
    if faiss is None:
        raise RuntimeError("faiss is not installed. Please `pip install faiss-cpu`.")

    # We'll convert to dense in manageable chunks to control memory.
    n_docs, n_feats = sparse_matrix.shape
    print("Converting sparse TF-IDF to dense float32 (chunked) and L2-normalizing ...")

    # Create index (inner product over normalized vectors == cosine similarity)
    index = faiss.IndexFlatIP(n_feats)

    # Temporary buffer for a chunk
    chunk_size = max(1, args.chunk_size)
    import numpy as np

    for start in tqdm(range(0, n_docs, chunk_size)):
        end = min(start + chunk_size, n_docs)
        # Convert slice to dense
        dense_chunk = sparse_matrix[start:end].toarray().astype('float32')
        # L2 normalize rows (avoid division by zero)
        faiss.normalize_L2(dense_chunk)
        index.add(dense_chunk)

    print(f"FAISS index built with {index.ntotal} vectors (dim={n_feats}).")
    return index

#############################################
# Persistence
#############################################

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path: str):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


def write_artifacts(args: argparse.Namespace, index, texts, metadata, vectorizer):
    ensure_dir(args.data_dir)
    embeddings_path = os.path.join(args.data_dir, 'embeddings.faiss')
    texts_path = os.path.join(args.data_dir, 'texts.pkl')
    metadata_path = os.path.join(args.data_dir, 'metadata.pkl')
    vectorizer_path = os.path.join(args.data_dir, 'vectorizer.pkl')

    print("Writing artifacts ...")
    faiss.write_index(index, embeddings_path)
    save_pickle(texts, texts_path)
    save_pickle(metadata, metadata_path)
    save_pickle(vectorizer, vectorizer_path)

    print("Artifacts written:")
    print(f"  {embeddings_path}")
    print(f"  {texts_path}")
    print(f"  {metadata_path}")
    print(f"  {vectorizer_path}")

#############################################
# Main
#############################################

def main():
    args = parse_args()

    print("=== Agentic RAG Ingestion ===")
    print(f"Data directory: {args.data_dir}")

    # 1. Load texts
    texts, metadata = load_texts(args)

    # 2. Build + fit vectorizer
    vectorizer = build_vectorizer(args)
    X = fit_transform(vectorizer, texts, args)

    # 3. Build FAISS index
    index = build_faiss_index(X, args)

    if args.dry_run:
        print("Dry run enabled: Skipping writing artifacts.")
        return

    # 4. Persist artifacts
    write_artifacts(args, index, texts, metadata, vectorizer)

    print("\nIngestion complete. You can now run:")
    print('  python agentic.py "What is machine learning?"')

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Interrupted] Exiting.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
