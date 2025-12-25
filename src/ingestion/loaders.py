"""Document loaders using LangChain."""

from pathlib import Path
from typing import List, Union

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredHTMLLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document as LangChainDocument

from rag_core.common.logger import rag_logger
from rag_core.common.models import Document, DocumentType
from rag_core.ingestion.base import BaseLoader


class PDFLoader(BaseLoader):
    """PDF document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is PDF."""
        return Path(file_path).suffix.lower() == ".pdf"
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load PDF document using LangChain PyPDFLoader."""
        file_path = Path(file_path)
        documents = []
        
        try:
            loader = PyPDFLoader(str(file_path))
            lc_docs = loader.load()
            
            for lc_doc in lc_docs:
                doc = Document(
                    content=lc_doc.page_content,
                    metadata={
                        **lc_doc.metadata,
                        "file_name": file_path.name,
                        "file_path": str(file_path.absolute()),
                        "loader": "langchain_pypdf"
                    },
                    source=str(file_path),
                    doc_type=DocumentType.PDF
                )
                documents.append(doc)
            
            rag_logger.info(f"Loaded {len(documents)} pages from PDF: {file_path.name}")
            
        except Exception as e:
            rag_logger.error(f"Error loading PDF {file_path}: {str(e)}")
            raise
        
        return documents


class DOCXLoader(BaseLoader):
    """DOCX document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is DOCX."""
        return Path(file_path).suffix.lower() == ".docx"
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load DOCX document using LangChain Docx2txtLoader."""
        file_path = Path(file_path)
        
        try:
            loader = Docx2txtLoader(str(file_path))
            lc_docs = loader.load()
            
            documents = []
            for lc_doc in lc_docs:
                doc = Document(
                    content=lc_doc.page_content,
                    metadata={
                        **lc_doc.metadata,
                        "file_name": file_path.name,
                        "file_path": str(file_path.absolute()),
                        "loader": "langchain_docx"
                    },
                    source=str(file_path),
                    doc_type=DocumentType.DOCX
                )
                documents.append(doc)
            
            rag_logger.info(f"Loaded DOCX document: {file_path.name}")
            return documents
            
        except Exception as e:
            rag_logger.error(f"Error loading DOCX {file_path}: {str(e)}")
            raise


class TXTLoader(BaseLoader):
    """Plain text document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is TXT."""
        return Path(file_path).suffix.lower() == ".txt"
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load text document using LangChain TextLoader."""
        file_path = Path(file_path)
        
        try:
            loader = TextLoader(str(file_path), encoding="utf-8")
            lc_docs = loader.load()
            
            documents = []
            for lc_doc in lc_docs:
                doc = Document(
                    content=lc_doc.page_content,
                    metadata={
                        **lc_doc.metadata,
                        "file_name": file_path.name,
                        "file_path": str(file_path.absolute()),
                        "loader": "langchain_text"
                    },
                    source=str(file_path),
                    doc_type=DocumentType.TXT
                )
                documents.append(doc)
            
            rag_logger.info(f"Loaded text document: {file_path.name}")
            return documents
            
        except Exception as e:
            rag_logger.error(f"Error loading TXT {file_path}: {str(e)}")
            raise


class HTMLLoader(BaseLoader):
    """HTML document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is HTML."""
        suffix = Path(file_path).suffix.lower()
        return suffix in [".html", ".htm"]
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load HTML document using LangChain UnstructuredHTMLLoader."""
        file_path = Path(file_path)
        
        try:
            loader = UnstructuredHTMLLoader(str(file_path))
            lc_docs = loader.load()
            
            documents = []
            for lc_doc in lc_docs:
                doc = Document(
                    content=lc_doc.page_content,
                    metadata={
                        **lc_doc.metadata,
                        "file_name": file_path.name,
                        "file_path": str(file_path.absolute()),
                        "loader": "langchain_html"
                    },
                    source=str(file_path),
                    doc_type=DocumentType.HTML
                )
                documents.append(doc)
            
            rag_logger.info(f"Loaded HTML document: {file_path.name}")
            return documents
            
        except Exception as e:
            rag_logger.error(f"Error loading HTML {file_path}: {str(e)}")
            raise


class MarkdownLoader(BaseLoader):
    """Markdown document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is Markdown."""
        suffix = Path(file_path).suffix.lower()
        return suffix in [".md", ".markdown"]
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load Markdown document using LangChain UnstructuredMarkdownLoader."""
        file_path = Path(file_path)
        
        try:
            loader = UnstructuredMarkdownLoader(str(file_path))
            lc_docs = loader.load()
            
            documents = []
            for lc_doc in lc_docs:
                doc = Document(
                    content=lc_doc.page_content,
                    metadata={
                        **lc_doc.metadata,
                        "file_name": file_path.name,
                        "file_path": str(file_path.absolute()),
                        "loader": "langchain_markdown"
                    },
                    source=str(file_path),
                    doc_type=DocumentType.MARKDOWN
                )
                documents.append(doc)
            
            rag_logger.info(f"Loaded Markdown document: {file_path.name}")
            return documents
            
        except Exception as e:
            rag_logger.error(f"Error loading Markdown {file_path}: {str(e)}")
            raise


class JSONLoader(BaseLoader):
    """JSON document loader using LangChain."""
    
    def supports(self, file_path: Union[str, Path]) -> bool:
        """Check if file is JSON."""
        return Path(file_path).suffix.lower() == ".json"
    
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """Load JSON document."""
        file_path = Path(file_path)
        
        try:
            import json
            
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Convert JSON to text
            text = json.dumps(data, indent=2)
            
            document = Document(
                content=text,
                metadata={
                    "file_name": file_path.name,
                    "file_path": str(file_path.absolute()),
                    "format": "json",
                    "loader": "custom_json"
                },
                source=str(file_path),
                doc_type=DocumentType.JSON
            )
            
            rag_logger.info(f"Loaded JSON document: {file_path.name}")
            return [document]
            
        except Exception as e:
            rag_logger.error(f"Error loading JSON {file_path}: {str(e)}")
            raise
