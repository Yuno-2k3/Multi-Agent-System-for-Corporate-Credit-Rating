"""rag_utils.py
Lightweight RAG utilities: PDF extraction, chunking, embeddings and FAISS index persistence.

This module is intentionally minimal and dependency-tolerant: it will try to import
optional libraries (PyMuPDF, sentence-transformers, faiss) and raise clear errors
with instructions if they are missing.

Usage:
  from agents.rag_utils import ingest_texts_to_faiss
  ingest_texts_to_faiss(texts, meta_list, index_path="vector_db/example")

Note: This is a starting point — you can swap embedding models or vector stores.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not required if env vars already set

try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    import faiss
except Exception:
    faiss = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    RecursiveCharacterTextSplitter = None

import numpy as np
import sys
from pathlib import Path
import re
from functools import lru_cache

# Import smart retriever and classifier
try:
    # Add parent directory to path for utils import
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    from utils.smart_retriever import SmartRetriever
    from utils.pdf_classifier import PDFDocumentClassifier
except ImportError as e:
    SmartRetriever = None
    PDFDocumentClassifier = None
    print(f"⚠️ SmartRetriever/PDFClassifier not available: {e}")

_EMBED_MODEL = None


def _require_dependency(name: str, module_obj, install_hint: str) -> None:
    """Fail fast when critical optional dependency is missing."""
    if module_obj is None:
        raise ImportError(
            f"{name} is required for this operation. Install with: {install_hint}"
        )


def _resolve_chunk_params(
    chunk_size: int = 800,
    overlap: int = 100,
) -> tuple[int, int]:
    """Allow overriding chunk params via environment variables."""
    size = int(os.getenv("RAG_CHUNK_SIZE", chunk_size))
    ovl = int(os.getenv("RAG_CHUNK_OVERLAP", overlap))
    if size <= 0:
        raise ValueError("RAG_CHUNK_SIZE must be > 0")
    if ovl < 0 or ovl >= size:
        raise ValueError("RAG_CHUNK_OVERLAP must be >=0 and < chunk size")
    return size, ovl


def _parse_metadata_from_filename(filename: str) -> Dict[str, Any]:
    """Parse metadata from filename without LLM (fallback method)"""
    filename_lower = filename.lower()
    
    metadata = {
        "document_type": "methodology",  # Default
        "agency": None,
        "year": None,
        "filename": filename
    }
    
    # Detect agency
    if any(x in filename_lower for x in ['s&p', 'sp ', 'standard']):
        metadata['agency'] = 'S&P'
    elif 'moody' in filename_lower:
        metadata['agency'] = "Moody's"
    elif 'fitch' in filename_lower:
        metadata['agency'] = 'Fitch'
    elif 'fiin' in filename_lower:
        metadata['agency'] = 'FiinRatings'
    elif 'basel' in filename_lower:
        metadata['agency'] = 'Basel Committee'
    elif 'scope' in filename_lower:
        metadata['agency'] = 'Scope Ratings'
    elif 'world bank' in filename_lower:
        metadata['agency'] = 'World Bank'
    
    # Detect document type
    if any(x in filename_lower for x in ['methodology', 'criteria', 'framework']):
        metadata['document_type'] = 'methodology'
    elif any(x in filename_lower for x in ['definition', 'scale', 'ratings']):
        metadata['document_type'] = 'rating_scale'
    elif any(x in filename_lower for x in ['ratio', 'metric', 'glossary']):
        metadata['document_type'] = 'financial_ratios'
    elif any(x in filename_lower for x in ['guideline', 'credit risk']):
        metadata['document_type'] = 'methodology'
    
    # Extract year (4-digit number starting with 20)
    year_match = re.search(r'(20\d{2})', filename)
    if year_match:
        metadata['year'] = int(year_match.group(1))
    
    return metadata


def extract_text_from_pdf(path: str) -> List[Dict[str, Any]]:
    """Extract text per page from PDF. Returns list of dicts {'page': int, 'text': str}.

    Requires PyMuPDF (fitz)."""
    _require_dependency("PyMuPDF", fitz, "pip install pymupdf")
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        txt = page.get_text("text")
        pages.append({"page": i + 1, "text": txt})
    return pages


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """
    Chunk text using LangChain's RecursiveCharacterTextSplitter for better semantic chunking.
    Fallbacks to simple word splitting if RecursiveCharacterTextSplitter is not available.

    Args:
        text: full text to chunk
        chunk_size: target chunk size (characters), defaults to env var RAG_CHUNK_SIZE or 800
        overlap: overlap between chunks (characters), defaults to env var RAG_CHUNK_OVERLAP or 100

    Returns:
        list of text chunks
    """
    # Read from environment variables if not provided, then validate
    if chunk_size is None:
        chunk_size = int(os.getenv('RAG_CHUNK_SIZE', 800))
    if overlap is None:
        overlap = int(os.getenv('RAG_CHUNK_OVERLAP', 100))
    
    # Validate parameters
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must be >= 0 and < chunk_size, got overlap={overlap}, chunk_size={chunk_size}")

    if RecursiveCharacterTextSplitter is not None:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=len,
            # LangChain's default separators are usually good; uncomment and customize if needed
            # separators=["\n\n", "\n", " ", ""]
        )
        # create_documents returns Document objects; we only need the page_content
        docs = text_splitter.create_documents([text])
        return [doc.page_content for doc in docs]
    else:
        print("Warning: RecursiveCharacterTextSplitter not found. Falling back to simple word chunking.")
        words = text.split()
        chunks: List[str] = []
        i = 0
        if len(words) == 0:
            return []
        while i < len(words):
            chunk = " ".join(words[i : i + chunk_size])
            chunks.append(chunk)
            i += chunk_size - overlap
        return chunks


def get_embedding_model(name: str = "all-MiniLM-L6-v2"):
    global _EMBED_MODEL
    _require_dependency(
        "sentence-transformers",
        SentenceTransformer,
        "pip install sentence-transformers",
    )
    if _EMBED_MODEL is None:
        _EMBED_MODEL = SentenceTransformer(name)
    return _EMBED_MODEL


def build_faiss_index(embeddings: np.ndarray) -> "faiss.IndexFlatIP":
    # If faiss is not available, return the raw numpy embeddings as a fallback 'index'
    if faiss is None:
        return embeddings
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def persist_index_and_meta(index: "faiss.Index", texts: List[str], metas: List[Dict[str, Any]], out_dir: str):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    # write faiss index
    if faiss is None:
        # persist numpy embeddings
        np.save(p / "embeddings.npy", index)
    else:
        faiss.write_index(index, str(p / "index.faiss"))
    # write metadata and texts
    with open(p / "meta.json", "w", encoding="utf8") as f:
        json.dump({"texts": texts, "metas": metas}, f, ensure_ascii=False, indent=2)


def ingest_pdf_to_faiss(pdf_path: str, out_dir: str, embed_model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 800, overlap: int = 100) -> None:
    """High-level helper: extract PDF -> chunk -> embed -> build & persist FAISS index + meta."""
    pages = extract_text_from_pdf(pdf_path)
    
    # Parse metadata from filename (no LLM needed)
    filename = Path(pdf_path).name
    doc_metadata = _parse_metadata_from_filename(filename)
    print(f"[INFO] Parsed metadata from '{filename}': {doc_metadata.get('document_type', 'unknown')}")
    
    texts = []
    metas = []
    for p in pages:
        chunks = chunk_text(p["text"], chunk_size=chunk_size, overlap=overlap)
        for j, c in enumerate(chunks):
            texts.append(c)
            # Enrich metadata with parsed info
            chunk_meta = {
                "page": p["page"], 
                "chunk": j, 
                "source": filename,
                **doc_metadata  # Add document_type, agency, year
            }
            metas.append(chunk_meta)

    model = get_embedding_model(embed_model_name)
    emb = model.encode(texts, convert_to_numpy=True)
    if emb.dtype != np.float32:
        emb = emb.astype("float32")
    index = build_faiss_index(emb)
    persist_index_and_meta(index, texts, metas, out_dir)


def load_index_and_meta(dir_path: str) -> Tuple["faiss.Index", Dict[str, Any]]:
    p = Path(dir_path)
    if not p.exists():
        raise FileNotFoundError(f"Index directory not found: {dir_path}")
    # try faiss index first
    if (p / "index.faiss").exists() and faiss is not None:
        index = faiss.read_index(str(p / "index.faiss"))
    elif (p / "embeddings.npy").exists():
        index = np.load(p / "embeddings.npy")
    else:
        raise FileNotFoundError("No index.faiss or embeddings.npy found in index directory")
    meta = json.load(open(p / "meta.json", "r", encoding="utf8"))
    return index, meta


def retrieve(index: "faiss.Index", meta: Dict[str, Any], query_emb: np.ndarray, top_k: int = 5, query_text: str = "", context: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """Retrieve top_k results from FAISS index, optionally rerank with SmartRetriever."""
    q = query_emb.astype("float32")
    out = []
    # Get initial results (retrieve more for reranking)
    initial_k = top_k * 3 if SmartRetriever is not None else top_k
    
    if faiss is not None and hasattr(index, "search"):
        D, I = index.search(np.array([q]), initial_k)
        for idx, score in zip(I[0], D[0]):
            out.append({"text": meta["texts"][int(idx)], "meta": meta["metas"][int(idx)], "score": float(score)})
    else:
        # fallback: index is a numpy array of embeddings
        emb = index  # type: ignore
        # normalize for cosine similarity
        qn = q / (np.linalg.norm(q) + 1e-12)
        embn = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        sims = embn.dot(qn)
        idxs = np.argsort(-sims)[:initial_k]
        for i in idxs:
            out.append({"text": meta["texts"][int(i)], "meta": meta["metas"][int(i)], "score": float(sims[int(i)])})
    
    # Apply smart reranking if available
    if SmartRetriever is not None and query_text and out:
        try:
            retriever = SmartRetriever()
            out = retriever.rerank_results(out, query_text, top_k=top_k)
        except Exception as e:
            print(f"⚠️ Smart reranking failed: {e}. Using semantic results.")
            out = out[:top_k]
    else:
        out = out[:top_k]
    
    return out


def generate_rag_response(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    model: str = "mistral-large-latest",
    temperature: float = 0.0
) -> Dict[str, Any]:
    """
    Generate response using Mistral AI based on retrieved chunks
    
    Args:
        query: User question
        retrieved_chunks: List of retrieved chunks with text and metadata
        model: Mistral model name
        temperature: LLM temperature (0.0 = deterministic)
    
    Returns:
        Dictionary with response, sources, error
    """
    result = {
        "response": None,
        "sources": [],
        "error": None
    }
    
    # Check Mistral API key
    mistral_key = os.getenv("MISTRAL_API_KEY")
    if not mistral_key:
        result["error"] = "MISTRAL_API_KEY not found in environment"
        return result
    
    try:
        from langchain_mistralai import ChatMistralAI
    except ImportError:
        result["error"] = "langchain_mistralai not installed. Run: pip install langchain-mistralai"
        return result
    
    if not retrieved_chunks:
        result["error"] = "No retrieved chunks provided"
        return result
    
    try:
        # Build context from chunks
        context_parts = []
        sources = []
        
        for i, chunk in enumerate(retrieved_chunks):
            text = chunk.get("text", "")
            # Clean text
            text = re.sub(r'<[^>]+>', '', text)  # Remove HTML
            text = re.sub(r'\[.*?\]', '', text)  # Remove references
            text = ' '.join(text.split())  # Clean whitespace
            
            meta_info = chunk.get("meta", {})
            source = meta_info.get("source", "Unknown")
            page = meta_info.get("page", "N/A")
            score = chunk.get("score", 0.0)
            
            # Enhanced metadata
            doc_type = meta_info.get("document_type", "document")
            agency = meta_info.get("agency")
            year = meta_info.get("year")
            
            # Build source citation
            source_parts = [source]
            if doc_type:
                source_parts.append(f"[{doc_type}]")
            if agency:
                source_parts.append(f"({agency})")
            if year:
                source_parts.append(f"{year}")
            
            source_str = " ".join(source_parts)
            
            context_parts.append(f"[Source {i+1}: {source_str}, Page {page}]\n{text}")
            sources.append(f"{source_str}, Page {page}, Score: {score:.3f}")
        
        context = "\n\n".join(context_parts)
        result["sources"] = sources
        
        # Create prompt
        augmented_prompt = f"""You are an expert credit rating analyst. Answer the following question using the provided context from methodology documents.
        
Context:
{context}

Question: {query}

Instructions:
1. **Prioritize Context:** Base your answer primarily on the provided context.
2. **Use General Knowledge:** If the context is incomplete, you MAY use your general financial knowledge to explain concepts, provide reasoning, or fill gaps (e.g., standard industry benchmarks, logical relationships between metrics like ROE and Leverage).
3. **Think Step-by-Step:** Break down the logic. Explain the "Why" and "How".
4. **Structure:** Use clear headings (e.g., "Analysis", "Key Factors", "Conclusion").
5. **Cite Sources:** If you use information from the context, mention the source.

Answer:"""
        
        # Call Mistral AI
        llm = ChatMistralAI(
            model=model,
            temperature=temperature,
            mistral_api_key=mistral_key
        )
        
        resp = llm.invoke(augmented_prompt)
        
        if hasattr(resp, "content"):
            result["response"] = resp.content
        else:
            result["response"] = str(resp)
        
        return result
        
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        import traceback
        print(f"Error in generate_rag_response: {traceback.format_exc()}")
        return result


def rag_query(
    query: str,
    index_dir: str | List[str] = "data/pdf_index",
    top_k: int = 5,
    model: str = "mistral-large-latest",
    temperature: float = 0.0
) -> Dict[str, Any]:
    """
    Complete RAG query: retrieve + generate response.
    Supports searching across multiple index directories.
    
    Args:
        query: User question
        index_dir: Directory or list of directories containing FAISS index
        top_k: Number of chunks to retrieve (per index if multiple)
        model: Mistral model name
        temperature: LLM temperature
    
    Returns:
        Dictionary with retrieved_chunks, response, sources, error
    """
    result = {
        "query": query,
        "retrieved_chunks": [],
        "response": None,
        "sources": [],
        "error": None
    }
    
    try:
        # Normalize index_dir to list
        index_dirs = [index_dir] if isinstance(index_dir, str) else index_dir
        
        all_chunks = []
        embed_model = get_embedding_model()
        query_emb = embed_model.encode([query])[0]
        
        for idx_d in index_dirs:
            try:
                # 1. Load FAISS index
                index, meta = load_index_and_meta(idx_d)
                
                # 2. Retrieve relevant chunks
                chunks = retrieve(
                    index=index,
                    meta=meta,
                    query_emb=query_emb,
                    top_k=top_k,
                    query_text=query
                )
                
                # Tag chunks with source index for debugging/context
                for c in chunks:
                    c["source_index"] = Path(idx_d).name
                    
                all_chunks.extend(chunks)
                
            except Exception as e:
                print(f"⚠️ Failed to search index {idx_d}: {e}")
                continue
        
        if not all_chunks:
            result["error"] = "No relevant chunks found in any index"
            return result
        
        # Sort combined chunks by score (descending) and take top_k * 2 global
        all_chunks.sort(key=lambda x: x.get("score", 0), reverse=True)
        final_chunks = all_chunks[:top_k * 2]
        
        result["retrieved_chunks"] = final_chunks
        
        # 3. Generate response using Mistral
        generation_result = generate_rag_response(
            query=query,
            retrieved_chunks=final_chunks,
            model=model,
            temperature=temperature
        )
        
        result["response"] = generation_result.get("response")
        result["sources"] = generation_result.get("sources", [])
        result["error"] = generation_result.get("error")
        
        return result
        
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        import traceback
        result["traceback"] = traceback.format_exc()
        return result
