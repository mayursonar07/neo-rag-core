"""
Flask Web Application with RAG Integration
===========================================

A complete Flask app showing how to integrate neo-rag-core.

Installation:
    pip install flask
    pip install -e /path/to/neo-rag-core

Usage:
    export OPENAI_API_KEY="sk-..."
    python flask_app_example.py
    
    # Query via API:
    curl -X POST http://localhost:5000/api/query \
      -H "Content-Type: application/json" \
      -d '{"question": "What is RAG?"}'
"""

from flask import Flask, request, jsonify, render_template_string
from rag_core.pipeline import RAGPipeline
import os

app = Flask(__name__)

# Initialize RAG pipeline once at startup
print("Initializing RAG pipeline...")
rag = RAGPipeline()

# Optional: Ingest documents on startup
DOCS_FOLDER = os.getenv("DOCS_FOLDER", "./docs")
if os.path.exists(DOCS_FOLDER):
    print(f"Ingesting documents from {DOCS_FOLDER}...")
    num_chunks = rag.ingest_documents(DOCS_FOLDER)
    print(f"✓ Created {num_chunks} chunks")
else:
    print(f"⚠ No documents folder found at {DOCS_FOLDER}")

# API Routes
@app.route("/api/query", methods=["POST"])
def query():
    """Query endpoint - Main RAG functionality"""
    try:
        data = request.json
        question = data.get("question")
        
        if not question:
            return jsonify({"error": "Question is required"}), 400
        
        # Query the RAG system
        result = rag.query(question)
        
        return jsonify({
            "question": question,
            "answer": result.answer,
            "sources": result.sources,
            "num_chunks_retrieved": len(result.retrieved_chunks),
            "processing_time": result.processing_time
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/ingest", methods=["POST"])
def ingest():
    """Ingest new documents"""
    try:
        data = request.json
        file_path = data.get("file_path")
        
        if not file_path:
            return jsonify({"error": "file_path is required"}), 400
        
        if not os.path.exists(file_path):
            return jsonify({"error": f"Path not found: {file_path}"}), 404
        
        # Ingest new documents
        num_chunks = rag.ingest_documents(file_path)
        
        return jsonify({
            "status": "success",
            "chunks_created": num_chunks,
            "file_path": file_path
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "service": "RAG API"})

# Web UI (Optional)
@app.route("/")
def index():
    """Simple web interface"""
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Chat</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
            .chat-box { border: 1px solid #ddd; padding: 20px; margin: 20px 0; min-height: 300px; }
            input[type="text"] { width: 70%; padding: 10px; }
            button { padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer; }
            button:hover { background: #0056b3; }
            .answer { background: #f0f0f0; padding: 15px; margin: 10px 0; border-radius: 5px; }
            .sources { color: #666; font-size: 0.9em; margin-top: 10px; }
        </style>
    </head>
    <body>
        <h1>🤖 RAG Chat Interface</h1>
        <div class="chat-box" id="chatBox"></div>
        <div>
            <input type="text" id="questionInput" placeholder="Ask a question..." />
            <button onclick="askQuestion()">Ask</button>
        </div>
        
        <script>
            async function askQuestion() {
                const input = document.getElementById('questionInput');
                const question = input.value;
                if (!question) return;
                
                const chatBox = document.getElementById('chatBox');
                chatBox.innerHTML += `<p><strong>You:</strong> ${question}</p>`;
                input.value = '';
                
                try {
                    const response = await fetch('/api/query', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({question})
                    });
                    
                    const data = await response.json();
                    
                    if (data.error) {
                        chatBox.innerHTML += `<p class="answer"><strong>Error:</strong> ${data.error}</p>`;
                    } else {
                        let html = `<div class="answer"><strong>Assistant:</strong> ${data.answer}`;
                        if (data.sources && data.sources.length > 0) {
                            html += `<div class="sources">📄 Sources: ${data.sources.join(', ')}</div>`;
                        }
                        html += `</div>`;
                        chatBox.innerHTML += html;
                    }
                    
                    chatBox.scrollTop = chatBox.scrollHeight;
                } catch (error) {
                    chatBox.innerHTML += `<p class="answer"><strong>Error:</strong> ${error.message}</p>`;
                }
            }
            
            document.getElementById('questionInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') askQuestion();
            });
        </script>
    </body>
    </html>
    """
    return render_template_string(html)

if __name__ == "__main__":
    print("\n" + "="*60)
    print("RAG Flask App Running")
    print("="*60)
    print("\nEndpoints:")
    print("  - Web UI:     http://localhost:5000/")
    print("  - API Query:  POST http://localhost:5000/api/query")
    print("  - API Ingest: POST http://localhost:5000/api/ingest")
    print("  - Health:     GET  http://localhost:5000/api/health")
    print("\nPress Ctrl+C to stop")
    print("="*60 + "\n")
    
    app.run(debug=True, host="0.0.0.0", port=5000)
