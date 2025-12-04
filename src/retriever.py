"""
RAG Retriever using FAISS and sentence transformers
Uses pre-built indices
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    FAISS_INDEX_PATH,
    FAISS_META_PATH,
    RETRIEVAL_DOCS_PATH,
    RETRIEVER_MODEL,
    TOP_K_DOCUMENTS
)


class FAISSRetriever:
    """Retriever using FAISS index and embeddings"""
    
    def __init__(self):
        """Initialize with pre-built FAISS index"""
        print(f"Loading embedding model: {RETRIEVER_MODEL}")
        self.encoder = SentenceTransformer(RETRIEVER_MODEL)
        
        # Load FAISS index
        if not FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS index not found at {FAISS_INDEX_PATH}")
        
        print(f"Loading FAISS index: {FAISS_INDEX_PATH}")
        self.index = faiss.read_index(str(FAISS_INDEX_PATH))
        
        # Load metadata
        if not FAISS_META_PATH.exists():
            raise FileNotFoundError(f"FAISS metadata not found at {FAISS_META_PATH}")
        
        with open(FAISS_META_PATH) as f:
            self.meta = json.load(f)
        
        # Load documents
        if not RETRIEVAL_DOCS_PATH.exists():
            raise FileNotFoundError(f"Retrieval docs not found at {RETRIEVAL_DOCS_PATH}")
        
        with open(RETRIEVAL_DOCS_PATH) as f:
            docs_data = json.load(f)
            # Handle both list of dicts and list of strings
            if isinstance(docs_data, list):
                self.documents = docs_data
            else:
                self.documents = [docs_data]
        
        print(f"Loaded {len(self.documents)} documents")
    
    def retrieve(self, query: str, top_k: int = None) -> list:
        """
        Retrieve top-k most relevant documents
        
        Args:
            query: Search query
            top_k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents with scores
        """
        if top_k is None:
            top_k = TOP_K_DOCUMENTS
        
        # Encode query
        query_embedding = self.encoder.encode([query], convert_to_numpy=True)
        query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        
        # Search FAISS index
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Format results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.documents):
                doc = self.documents[idx]
                # Handle both dict format and string format
                content = doc.get('text', doc) if isinstance(doc, dict) else doc
                results.append({
                    "content": content,
                    "score": float(1.0 - distance)  # Convert distance to similarity
                })
        
        return results


# Global instance
_retriever = None

def get_retriever():
    """Get or create retriever instance"""
    global _retriever
    if _retriever is None:
        _retriever = FAISSRetriever()
    return _retriever

