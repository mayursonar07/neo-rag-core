"""Vector store implementations using LangChain."""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.vectorstores import FAISS, Chroma
from langchain_core.documents import Document as LangChainDocument

from rag_core.common.logger import rag_logger
from rag_core.common.models import Chunk, RetrievalResult
from rag_core.common.utils import ensure_directory
from rag_core.retrieval.base import BaseVectorStore


class FAISSVectorStore(BaseVectorStore):
    """FAISS vector store implementation using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize FAISS vector store using LangChain."""
        super().__init__(config)
        
        self.persist_dir = Path(config.get("persist_directory", "./vector_store"))
        self.metric = config.get("similarity_metric", "cosine")
        
        # Store chunks separately
        self.chunks: List[Chunk] = []
        self.store: Optional[FAISS] = None
        self._embedding_function = None
        
        rag_logger.info("Initialized LangChain FAISS vector store")
    
    def set_embedding_function(self, embedding_function):
        """Set the embedding function."""
        self._embedding_function = embedding_function
        
        # Try to load existing index
        if (self.persist_dir / "index.faiss").exists():
            try:
                self.store = FAISS.load_local(
                    str(self.persist_dir),
                    self._embedding_function,
                    allow_dangerous_deserialization=True
                )
                # Load chunks metadata
                chunks_path = self.persist_dir / "chunks.pkl"
                if chunks_path.exists():
                    with open(chunks_path, 'rb') as f:
                        self.chunks = pickle.load(f)
                rag_logger.info(f"Loaded existing FAISS index with {len(self.chunks)} chunks")
            except Exception as e:
                rag_logger.warning(f"Could not load existing index: {str(e)}")
    
    def add_chunks(self, chunks: List[Chunk]) -> None:
        """Add chunks to FAISS index using LangChain."""
        if not chunks or not self._embedding_function:
            return
        
        # Convert chunks to LangChain documents
        langchain_docs = []
        for chunk in chunks:
            doc = LangChainDocument(
                page_content=chunk.content,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata
                }
            )
            langchain_docs.append(doc)
        
        # Create or add to FAISS store
        if self.store is None:
            self.store = FAISS.from_documents(
                langchain_docs,
                self._embedding_function
            )
        else:
            self.store.add_documents(langchain_docs)
        
        self.chunks.extend(chunks)
        rag_logger.info(f"Added {len(chunks)} chunks to LangChain FAISS index")
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
        filters: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """Search FAISS index using LangChain."""
        if self.store is None:
            rag_logger.warning("FAISS store is empty")
            return []
        
        # Use LangChain's similarity search with score
        # We need to convert query_embedding to text for LangChain
        # For now, use similarity_search_by_vector
        results_with_scores = self.store.similarity_search_with_score_by_vector(
            query_embedding,
            k=top_k
        )
        
        # Build retrieval results
        retrieval_results = []
        for idx, (doc, score) in enumerate(results_with_scores):
            # Apply score threshold
            if score < score_threshold:
                continue
            
            # Reconstruct chunk
            chunk = Chunk(
                content=doc.page_content,
                chunk_id=doc.metadata.get("chunk_id"),
                doc_id=doc.metadata.get("doc_id"),
                chunk_index=doc.metadata.get("chunk_index", 0),
                metadata={k: v for k, v in doc.metadata.items() 
                         if k not in ["chunk_id", "doc_id", "chunk_index"]}
            )
            
            # Apply filters
            if filters and not self._matches_filters(chunk, filters):
                continue
            
            result = RetrievalResult(
                chunk=chunk,
                score=float(score),
                rank=idx
            )
            retrieval_results.append(result)
        
        return retrieval_results
    
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks from FAISS index."""
        # FAISS doesn't support deletion, so we rebuild the index
        chunk_ids_set = set(chunk_ids)
        remaining_chunks = [c for c in self.chunks if c.chunk_id not in chunk_ids_set]
        
        # Rebuild index
        self.clear()
        if remaining_chunks:
            self.add_chunks(remaining_chunks)
        
        rag_logger.info(f"Deleted {len(chunk_ids)} chunks from FAISS index")
    
    def clear(self) -> None:
        """Clear FAISS index."""
        self.store = None
        self.chunks = []
        rag_logger.info("Cleared FAISS index")
    
    def persist(self) -> None:
        """Persist FAISS index to disk using LangChain."""
        if self.store is None:
            rag_logger.warning("No FAISS store to persist")
            return
        
        ensure_directory(self.persist_dir)
        
        # Save LangChain FAISS store
        self.store.save_local(str(self.persist_dir))
        
        # Save chunks metadata
        chunks_path = self.persist_dir / "chunks.pkl"
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)
        
        rag_logger.info(f"Persisted FAISS index to {self.persist_dir}")
    
    def _matches_filters(self, chunk: Chunk, filters: Dict) -> bool:
        """Check if chunk matches filters."""
        for key, value in filters.items():
            if key not in chunk.metadata:
                return False
            if chunk.metadata[key] != value:
                return False
        return True


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB vector store implementation using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize ChromaDB vector store using LangChain."""
        super().__init__(config)
        
        self.persist_dir = Path(config.get("persist_directory", "./chroma_db"))
        
        # Store chunks separately
        self.chunks: List[Chunk] = []
        self.store: Optional[Chroma] = None
        self._embedding_function = None
        
        rag_logger.info("Initialized LangChain ChromaDB vector store")
    
    def set_embedding_function(self, embedding_function):
        """Set the embedding function."""
        self._embedding_function = embedding_function
        
        # Initialize ChromaDB with LangChain
        self.store = Chroma(
            collection_name=self.index_name,
            embedding_function=self._embedding_function,
            persist_directory=str(self.persist_dir)
        )
        
        # Try to load chunks metadata
        chunks_path = self.persist_dir / "chunks.pkl"
        if chunks_path.exists():
            try:
                with open(chunks_path, 'rb') as f:
                    self.chunks = pickle.load(f)
                rag_logger.info(f"Loaded existing Chroma index with {len(self.chunks)} chunks")
            except Exception as e:
                rag_logger.warning(f"Could not load chunks metadata: {str(e)}")
    
    def add_chunks(self, chunks: List[Chunk]) -> None:
        """Add chunks to ChromaDB using LangChain."""
        if not chunks or not self.store:
            return
        
        # Convert chunks to LangChain documents
        langchain_docs = []
        ids = []
        for chunk in chunks:
            doc = LangChainDocument(
                page_content=chunk.content,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    **chunk.metadata
                }
            )
            langchain_docs.append(doc)
            ids.append(chunk.chunk_id)
        
        # Add to Chroma store
        self.store.add_documents(langchain_docs, ids=ids)
        
        self.chunks.extend(chunks)
        rag_logger.info(f"Added {len(chunks)} chunks to LangChain ChromaDB")
    
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
        filters: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """Search ChromaDB using LangChain."""
        if self.store is None:
            rag_logger.warning("Chroma store is empty")
            return []
        
        # Use LangChain's similarity search with score
        results_with_scores = self.store.similarity_search_with_score_by_vector(
            query_embedding,
            k=top_k
        )
        
        # Build retrieval results
        retrieval_results = []
        for idx, (doc, score) in enumerate(results_with_scores):
            # Apply score threshold
            if score < score_threshold:
                continue
            
            # Reconstruct chunk
            chunk = Chunk(
                content=doc.page_content,
                chunk_id=doc.metadata.get("chunk_id"),
                doc_id=doc.metadata.get("doc_id"),
                chunk_index=doc.metadata.get("chunk_index", 0),
                metadata={k: v for k, v in doc.metadata.items() 
                         if k not in ["chunk_id", "doc_id", "chunk_index"]}
            )
            
            # Apply filters
            if filters and not self._matches_filters(chunk, filters):
                continue
            
            result = RetrievalResult(
                chunk=chunk,
                score=float(score),
                rank=idx
            )
            retrieval_results.append(result)
        
        return retrieval_results
    
    def delete(self, chunk_ids: List[str]) -> None:
        """Delete chunks from ChromaDB."""
        if self.store is None:
            return
        
        self.store.delete(ids=chunk_ids)
        
        # Update chunks list
        chunk_ids_set = set(chunk_ids)
        self.chunks = [c for c in self.chunks if c.chunk_id not in chunk_ids_set]
        
        rag_logger.info(f"Deleted {len(chunk_ids)} chunks from ChromaDB")
    
    def clear(self) -> None:
        """Clear ChromaDB index."""
        if self.store is None:
            return
        
        # Delete all documents
        self.store.delete_collection()
        
        # Recreate collection
        if self._embedding_function:
            self.store = Chroma(
                collection_name=self.index_name,
                embedding_function=self._embedding_function,
                persist_directory=str(self.persist_dir)
            )
        
        self.chunks = []
        rag_logger.info("Cleared ChromaDB index")
    
    def persist(self) -> None:
        """Persist ChromaDB (persists automatically but save chunks metadata)."""
        if self.store is None:
            return
        
        ensure_directory(self.persist_dir)
        
        # Save chunks metadata
        chunks_path = self.persist_dir / "chunks.pkl"
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)
        
        rag_logger.info(f"Persisted chunks metadata to {self.persist_dir}")
    
    def _matches_filters(self, chunk: Chunk, filters: Dict) -> bool:
        """Check if chunk matches filters."""
        for key, value in filters.items():
            if key not in chunk.metadata:
                return False
            if chunk.metadata[key] != value:
                return False
        return True
        """Build Meilisearch filter string."""
        # Simple filter building (can be enhanced)
        filter_parts = []
        for key, value in filters.items():
            if isinstance(value, str):
                filter_parts.append(f'{key} = "{value}"')
            else:
                filter_parts.append(f'{key} = {value}')
        return " AND ".join(filter_parts)
