"""
FastAPI Application with RAG Integration
=========================================

A production-ready FastAPI app with automatic API documentation.

Installation:
    pip install fastapi uvicorn
    pip install -e /path/to/neo-rag-core

Usage:
    export OPENAI_API_KEY="sk-..."
    uvicorn fastapi_app_example:app --reload
    
    # Visit http://localhost:8000/docs for interactive API documentation
    
    # Or query via API:
    curl -X POST http://localhost:8000/query \
      -H "Content-Type: application/json" \
      -d '{"question": "What is RAG?"}'
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from rag_core.pipeline import RAGPipeline
import os
import asyncio

# Initialize FastAPI app
app = FastAPI(
    title="RAG API",
    description="Production-ready RAG (Retrieval-Augmented Generation) API powered by neo-rag-core",
    version="1.0.0"
)

# Initialize RAG pipeline
rag = None

@app.on_event("startup")
async def startup_event():
    """Initialize RAG pipeline and load documents on startup"""
    global rag
    print("Initializing RAG pipeline...")
    rag = RAGPipeline()
    
    # Optional: Ingest documents on startup
    docs_folder = os.getenv("DOCS_FOLDER", "./docs")
    if os.path.exists(docs_folder):
        print(f"Ingesting documents from {docs_folder}...")
        num_chunks = rag.ingest_documents(docs_folder)
        print(f"✓ Created {num_chunks} chunks")
    else:
        print(f"⚠ No documents folder found at {docs_folder}")
    
    print("✓ RAG API ready!")

# Request/Response Models
class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask", example="What is RAG?")
    stream: bool = Field(False, description="Whether to stream the response")
    top_k: int = Field(5, description="Number of chunks to retrieve", ge=1, le=20)

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: Optional[List[str]] = None
    num_chunks_retrieved: int
    processing_time: float

class IngestRequest(BaseModel):
    source_path: str = Field(..., description="Path to documents to ingest", example="./docs")
    recursive: bool = Field(True, description="Whether to search directories recursively")

class IngestResponse(BaseModel):
    status: str
    chunks_created: int
    source_path: str

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str

# Endpoints
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(request: QueryRequest):
    """
    Query the RAG system with a question.
    
    Returns an answer based on the ingested documents along with source citations.
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        # Update config if top_k is different
        if request.top_k != 5:
            rag.update_config("retrieval.top_k", request.top_k)
        
        # Query the RAG system
        result = rag.query(request.question, stream=request.stream)
        
        if request.stream:
            # For streaming, you'd need to handle this differently
            # This is a simplified version
            raise HTTPException(status_code=501, detail="Streaming not implemented in this example")
        
        return QueryResponse(
            question=request.question,
            answer=result.answer,
            sources=result.sources,
            num_chunks_retrieved=len(result.retrieved_chunks),
            processing_time=result.processing_time
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")

@app.post("/ingest", response_model=IngestResponse, tags=["RAG"])
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Ingest new documents into the RAG system.
    
    This endpoint processes documents and adds them to the vector store.
    For large document sets, consider using background tasks.
    """
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    if not os.path.exists(request.source_path):
        raise HTTPException(status_code=404, detail=f"Path not found: {request.source_path}")
    
    try:
        # Ingest documents (synchronously for this example)
        # For production, use background_tasks for large ingestions
        num_chunks = rag.ingest_documents(
            request.source_path,
            recursive=request.recursive
        )
        
        return IngestResponse(
            status="success",
            chunks_created=num_chunks,
            source_path=request.source_path
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if rag is not None else "initializing",
        service="RAG API",
        version="1.0.0"
    )

@app.get("/", tags=["System"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG API is running",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "query": "POST /query",
            "ingest": "POST /ingest"
        }
    }

# Example background task for async ingestion
async def ingest_documents_background(source_path: str, recursive: bool = True):
    """Background task for document ingestion"""
    try:
        print(f"Starting background ingestion: {source_path}")
        num_chunks = rag.ingest_documents(source_path, recursive=recursive)
        print(f"✓ Background ingestion complete: {num_chunks} chunks created")
    except Exception as e:
        print(f"✗ Background ingestion failed: {str(e)}")

# Optional: Add CORS middleware for web clients
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("RAG FastAPI Application")
    print("="*60)
    print("\nStarting server...")
    print("\nEndpoints:")
    print("  - Interactive Docs: http://localhost:8000/docs")
    print("  - API Root:         http://localhost:8000/")
    print("  - Query:            POST http://localhost:8000/query")
    print("  - Ingest:           POST http://localhost:8000/ingest")
    print("  - Health:           GET  http://localhost:8000/health")
    print("\nPress Ctrl+C to stop")
    print("="*60 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
