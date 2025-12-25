# RAG Pipeline - Developer Guide

**Attach this file to AI assistant → Copy prompt → Get production code**

---

## 🚀 Sample Prompts

### Prompt 1: Insurance App (Flask)

```
Create Flask app for INSURANCE using RAGPipeline:
- System prompt: Insurance expert, no financial advice, policy-only answers, cite sections, disclaimers
- Temperature: 0.3, GPT-4
- Endpoints: POST /api/query (with sources), POST /api/ingest, GET /api/health
- Security: PII detection, audit logging to ./logs/insurance_queries.log
- Load from ./insurance_policies/ on startup
```

### Prompt 2: Banking App (FastAPI Multi-Tenant)

```
Create FastAPI for BANKING with multi-tenant RAG:
- System prompt: Banking expert, no account access, no investment advice, KYC/AML compliance
- Temperature: 0.2, tenant-isolated vector stores at ./data/tenants/{tenant_id}/
- Endpoints: POST /api/{tenant_id}/query, /ingest, /documents
- Security: PII redaction, API key auth, rate limiting (20/min), audit trail
- Response templates: account queries → "log in to banking", investment → "consult advisor"
```

### Prompt 3: Healthcare App (Streamlit HIPAA)

```
Create Streamlit for HEALTHCARE facility info:
- System prompt: NEVER diagnose/prescribe, educational only, always recommend provider, emergency → 911
- Temperature: 0.2, GPT-4
- UI: Chat interface, disclaimer banner, file upload, emergency button
- Security: PHI detection (block SSN/MRN), PII redaction, no patient logging
- Load from ./healthcare_docs/, HIPAA disclaimer in all responses
```

### Prompt 4: PLM Engineering App (FastAPI)

```
Create FastAPI for PLM technical docs:
- System prompt: PLM expert, engineering terms, BOM/ECO workflows, no approval authority
- Temperature: 0.4, hybrid search + reranking
- Endpoints: POST /api/query (with filters), /ingest, GET /api/part/{part_number}
- Metadata: Extract part numbers, revisions, effectivity dates
- Responses: cite standards (ISO/FDA/CE), redirect approvals to ECO process
```

---

## 🏗️ RAGPipeline Quick Reference

```python
from rag_core.pipeline import RAGPipeline

# Initialize
rag = RAGPipeline(config={
    "generation": {
        "llm": {"provider": "openai", "model": "gpt-4", "temperature": 0.3},
        "prompts": {
            "system": "You are [DOMAIN] expert. GUARDRAILS: [rules]. DISCLAIMERS: [text]",
            "user_template": "Context: {context}\nQuestion: {question}\nAnswer:"
        }
    },
    "vectorstore": {"provider": "chroma", "persist_directory": "./data/vectors"},
    "security": {"pii_detection": true, "sanitize_inputs": true}
})

# Use
rag.ingest_documents("./docs/")
result = rag.query("question")
```

---

## 🎯 Industry Prompt Patterns

### Insurance
```yaml
system: "Insurance expert. NEVER guarantee coverage. ALWAYS cite policy sections. Disclaimers required."
temperature: 0.3
security: {pii_detection: true, audit_trail: true}
```

### Banking
```yaml
system: "Banking expert. NO account access. NO investment advice. KYC/AML compliance."
temperature: 0.2
security: {pii_detection: true, pii_redaction: true}
```

### Healthcare
```yaml
system: "Healthcare info. NEVER diagnose/prescribe. Educational only. Emergency → 911."
temperature: 0.2
security: {phi_detection: true, no_personal_health_data: true}
```

### PLM/Engineering
```yaml
system: "PLM expert. Engineering terms. NO approvals. Cite standards (ISO/FDA/CE)."
temperature: 0.4
features: {hybrid_search: true, reranking: true, metadata_extraction: true}
```

### Legal
```yaml
system: "Legal research. NOT legal advice. Quote exactly. Recommend attorney consultation."
temperature: 0.1
security: {audit_logging: true, exact_quoting: true}
```

### Retail
```yaml
system: "Customer service. Friendly tone. NO account access. Escalate complex issues."
temperature: 0.6
model: "gpt-3.5-turbo"
```

---

## 🔐 Security Configs

```yaml
# PII/PHI Protection
security:
  pii_detection: true          # SSN, account numbers
  phi_detection: true          # Medical records, patient IDs
  sanitize_inputs: true
  sensitive_data_redaction: true

# Audit Logging
logging:
  audit_trail: true
  log_file: "./logs/queries.log"
  retention_days: 90
  log_format: "json"

# Topic Control
security:
  allowed_topics: ["products", "policies", "procedures"]
  prohibited_topics: ["account_access", "financial_advice", "medical_diagnosis"]
```

---

## 🔧 Advanced Features

**Multi-Tenant:**
```python
rag = RAGPipeline(config={
    "vectorstore": {"persist_directory": f"./data/tenants/{tenant_id}/vectors"}
})
```

**Hybrid Search:**
```yaml
retrieval: {search_type: "hybrid", hybrid_config: {alpha: 0.5}, k: 5}
```

**Reranking:**
```yaml
retrieval: {reranking: {enabled: true, top_n: 3}}
```

**Metadata Filtering:**
```python
rag.query("question", metadata_filter={"dept": "eng", "revision": "C"})
```

---

## ✅ Production Checklist

- ✅ System prompt with domain expertise + guardrails
- ✅ Appropriate temperature (0.1-0.3 compliance, 0.5-0.7 conversational)
- ✅ PII/PHI detection if needed
- ✅ Audit logging for compliance
- ✅ Error handling + safe error messages
- ✅ Rate limiting + authentication
- ✅ Disclaimers appropriate for industry

---

## 🆘 Quick Fixes

**Hallucinations:** Lower temp (0.1-0.3), strengthen "ONLY use context" in system prompt
**PII leaks:** Enable `pii_detection: true`, add output sanitization
**Slow:** Use gpt-3.5-turbo, reduce `k`, enable caching
**Inaccurate:** Enable reranking, hybrid search, larger chunks

---

**Attach this file to AI → Copy prompt → Paste → Get code!**
