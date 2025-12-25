# Setup Guide

**5 steps to get RAG running in your app.**

---

## 📋 Prerequisites

- Python 3.9+
- OpenAI API key

---

## 🚀 Setup Steps

### Step 1: Install the Library

```bash
pip install -e /path/to/neo-rag-core
```

Or if neo-rag-core is in your project:
```bash
pip install -e ./neo-rag-core
```

---

### Step 2: Set API Key

**Windows (PowerShell):**
```powershell
$env:OPENAI_API_KEY="sk-your-key-here"
```

**Linux/Mac:**
```bash
export OPENAI_API_KEY="sk-your-key-here"
```

Or create `.env` file in your project root:
```
OPENAI_API_KEY=sk-your-key-here
```

---

### Step 3: Create Your App File

Create `app.py`:

```python
from rag_core.pipeline import RAGPipeline

# Initialize RAG
rag = RAGPipeline()

# Ingest your documents
rag.ingest_documents("./documents/")

# Query
result = rag.query("What is this about?")
print(result.answer)
```

---

### Step 4: Add Your Documents

Create `documents/` folder and add your files:
```
your-project/
├── app.py
├── documents/
│   ├── file1.pdf
│   ├── file2.txt
│   └── file3.docx
└── neo-rag-core/
```

---

### Step 5: Run It

```bash
python app.py
```

**Done!** ✅

---

## 🎯 Next Steps (Optional)

### Want Industry-Specific Config?

See **[AI_DEVELOPER_GUIDE.md](AI_DEVELOPER_GUIDE.md)** and use prompts to generate:
- Insurance app with compliance guardrails
- Banking app with PII protection
- Healthcare app (HIPAA-compliant)
- PLM engineering app

### Want to Customize Prompts?

Edit your code:
```python
rag = RAGPipeline(config={
    "generation": {
        "prompts": {
            "system": "You are an expert in [YOUR DOMAIN]..."
        }
    }
})
```

### Want Web API?

Use AI_DEVELOPER_GUIDE.md prompts to generate Flask/FastAPI apps automatically.

---

## 🆘 Troubleshooting

**Problem:** `ModuleNotFoundError: No module named 'rag_core'`  
**Fix:** Run `pip install -e /path/to/neo-rag-core` from your project directory

**Problem:** `AuthenticationError: Invalid API key`  
**Fix:** Check your OPENAI_API_KEY is set correctly

**Problem:** No documents found  
**Fix:** Verify `documents/` folder exists and contains files

**Problem:** Slow responses  
**Fix:** Use fewer documents or smaller files for testing

---

## 📚 Resources

- **AI_DEVELOPER_GUIDE.md** - Industry-specific prompts to generate complete apps
- **config/examples/** - Sample configurations
- **examples/** - Code examples (Flask, FastAPI, Streamlit)

---

**That's it! You're ready to build RAG applications.** 🎉
