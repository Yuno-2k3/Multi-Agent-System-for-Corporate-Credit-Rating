"""
Rebuild unified FAISS index including ALL PDFs:
- Methodology PDFs (existing in PDF/methodology)
- Industry reports (NEW)
- Investment guidelines (NEW)
- Macro outlook (NEW)

This creates a single pdf_index with all documents for unified RAG retrieval
"""
import sys
import re
import shutil
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(project_root))

print("=" * 80)
print("REBUILD UNIFIED FAISS INDEX - ALL PDFs")
print("=" * 80)

# Import RAG utilities
try:
    from agents.rag_utils import (
        ingest_pdf_to_faiss, 
        load_index_and_meta, 
        build_faiss_index, 
        persist_index_and_meta, 
        get_embedding_model
    )
    print("\n[OK] RAG utils imported successfully")
except ImportError as e:
    print(f"\n[ERROR] Cannot import RAG utils: {e}")
    sys.exit(1)

# Configuration
PDF_DIRECTORIES = [
    ("data/PDF/methodology", "Methodology (Credit Rating)"),
    ("data/PDF/industry_reports", "Industry Reports (Investment)"),
    ("data/PDF/investment_guidelines", "Investment Guidelines"),
    ("data/PDF/macro_outlook", "Macro Outlook"),
]

OUTPUT_DIR = "data/pdf_index"
TEMP_BASE = Path("data/pdf_index_temp")
CHUNK_SIZE = 800
OVERLAP = 100
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

def main():
    print("\n[INFO] Configuration:")
    print(f"  - Chunk size: {CHUNK_SIZE}")
    print(f"  - Overlap: {OVERLAP}")
    print(f"  - Embedding model: {EMBED_MODEL_NAME}")
    print(f"  - Output: {OUTPUT_DIR}/")
    
    # Collect all PDFs from all directories
    all_pdfs = []
    for pdf_dir, label in PDF_DIRECTORIES:
        pdf_path = Path(pdf_dir)
        if not pdf_path.exists():
            print(f"\n⚠️ Directory not found: {pdf_dir}")
            continue
        
        pdfs = list(pdf_path.glob("*.pdf"))
        if not pdfs:
            print(f"\n⚠️ No PDFs in {pdf_dir}")
            continue
        
        print(f"\n✅ {label}: {len(pdfs)} PDFs")
        for pdf in pdfs:
            size_mb = pdf.stat().st_size / (1024 * 1024)
            print(f"   - {pdf.name} ({size_mb:.2f} MB)")
            all_pdfs.append((pdf, label))
    
    if not all_pdfs:
        print("\n❌ No PDFs found in any directory!")
        sys.exit(1)
    
    print(f"\n{'='*80}")
    print(f"TOTAL: {len(all_pdfs)} PDFs to process")
    print(f"{'='*80}")
    
    # Create temp directory
    TEMP_BASE.mkdir(exist_ok=True)
    
    # Process each PDF
    temp_dirs = []
    for i, (pdf_path, label) in enumerate(all_pdfs, 1):
        print(f"\n[{i}/{len(all_pdfs)}] Processing: {pdf_path.name} ({label})")
        try:
            # Sanitize filename for Windows paths
            safe_name = re.sub(r'[–—/\\:*?"<>|]', '-', pdf_path.stem)
            temp_dir = TEMP_BASE / f"temp_{safe_name}"
            temp_dirs.append(temp_dir)
            
            # Extract and chunk PDF with classification
            ingest_pdf_to_faiss(
                pdf_path=str(pdf_path),
                out_dir=str(temp_dir),
                embed_model_name=EMBED_MODEL_NAME,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP
            )
            print(f"  ✅ Success")
        except Exception as e:
            print(f"  ❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Merge all temporary indices
    print(f"\n{'='*80}")
    print("MERGING ALL INDICES INTO UNIFIED INDEX")
    print(f"{'='*80}")
    
    all_texts = []
    all_metas = []
    
    for temp_dir in temp_dirs:
        if not temp_dir.exists():
            continue
        try:
            index, meta = load_index_and_meta(str(temp_dir))
            texts = meta["texts"]
            metas = meta["metas"]
            all_texts.extend(texts)
            all_metas.extend(metas)
            
            # Show category breakdown
            sources = set([m.get('source', 'Unknown') for m in metas])
            print(f"  ✅ {temp_dir.name}: {len(texts)} chunks from {len(sources)} source(s)")
        except Exception as e:
            print(f"  ⚠️ Failed to load {temp_dir.name}: {e}")
    
    if not all_texts:
        print(f"\n❌ No chunks collected!")
        sys.exit(1)
    
    print(f"\n[INFO] TOTAL CHUNKS: {len(all_texts)}")
    
    # Show breakdown by document type
    doc_types = {}
    for meta in all_metas:
        dtype = meta.get('document_type', 'unknown')
        doc_types[dtype] = doc_types.get(dtype, 0) + 1
    
    print(f"\n[INFO] Chunks by document type:")
    for dtype, count in sorted(doc_types.items(), key=lambda x: -x[1]):
        print(f"  - {dtype}: {count}")
    
    # Build unified index
    print(f"\n[INFO] Building unified FAISS index...")
    try:
        model = get_embedding_model(EMBED_MODEL_NAME)
        embeddings = model.encode(all_texts, convert_to_numpy=True, show_progress_bar=True)
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        
        unified_index = build_faiss_index(embeddings)
        print(f"[OK] FAISS index built: {len(all_texts)} vectors")
        
        # Backup existing index if it exists
        output_path = Path(OUTPUT_DIR)
        if output_path.exists():
            backup_path = Path(f"{OUTPUT_DIR}_backup_old")
            print(f"\n[INFO] Backing up existing index to {backup_path}/")
            if backup_path.exists():
                shutil.rmtree(backup_path)
            shutil.copytree(output_path, backup_path)
        
        # Save merged index
        persist_index_and_meta(unified_index, all_texts, all_metas, str(OUTPUT_DIR))
        print(f"✅ Unified index saved to: {OUTPUT_DIR}/")
        
    except Exception as e:
        print(f"❌ Failed to build unified index: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Cleanup temporary directories
    print(f"\n[INFO] Cleaning up temporary files...")
    try:
        shutil.rmtree(TEMP_BASE)
        print("[OK] Cleanup complete")
    except Exception as e:
        print(f"  ⚠️ Could not remove temp directory: {e}")
    
    # Final summary
    print(f"\n{'='*80}")
    print("UNIFIED INDEX BUILD COMPLETE")
    print(f"{'='*80}")
    print(f"\n✅ Successfully indexed {len(all_texts)} chunks from {len(all_pdfs)} PDFs")
    print(f"✅ Index location: {OUTPUT_DIR}/")
    
    print(f"\n[INFO] Index includes:")
    print(f"  - Methodology PDFs (credit rating methodologies)")
    print(f"  - Industry reports (sector outlooks)")
    print(f"  - Investment guidelines (decision frameworks)")
    print(f"  - Macro outlook (economic forecasts)")
    
    print(f"\n[INFO] Now you can:")
    print(f"  - Run credit rating with full RAG knowledge")
    print(f"  - Ask investment advisory questions")
    print(f"  - Query any methodology or industry outlook")

if __name__ == "__main__":
    main()
