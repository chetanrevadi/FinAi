"""
Configuration for Finance LLM with RAG
Uses pre-built models from FinAI
"""
import os
from pathlib import Path
import torch

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

# Model configuration
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
RETRIEVER_MODEL = "sentence-transformers/all-mpnet-base-v2"

# FAISS paths
FAISS_INDEX_PATH = MODELS_DIR / "faiss.index"
FAISS_META_PATH = MODELS_DIR / "faiss_meta.json"

# LoRA adapter path (pre-trained)
LORA_ADAPTER_PATH = MODELS_DIR / "lora" / "checkpoint-500"

# Retrieval documents
RETRIEVAL_DOCS_PATH = DATA_DIR / "retrieval_docs" / "docs.json"

# Generation parameters - optimized for speed
MAX_NEW_TOKENS = 128  # Reduced for faster generation
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 40

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Retrieval settings
TOP_K_DOCUMENTS = 3
MIN_RELEVANCE_SCORE = 0.25

