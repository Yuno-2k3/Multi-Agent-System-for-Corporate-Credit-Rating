"""
Build FAISS index from PDF files
Processes all PDFs in PDF/methodology directory and creates unified index
"""
import sys
import re
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(project_root))

print("="*80)
print("BUILD FAISS INDEX FOR RAG")
print("="*80)

# Check PDF directory
pdf_dir = Path("data/PDF/methodology")
if not pdf_dir.exists():
    print(f"❌ PDF directory not found: {pdf_dir}")
    sys.exit(1)

pdfs = list(pdf_dir.glob("*.pdf"))
print(f"\n✅ Found {len(pdfs)} PDF files:")
for pdf in pdfs:
    size_mb = pdf.stat().st_size / (1024 * 1024)
    print(f"   - {pdf.name} ({size_mb:.2f} MB)")

# Import indexing functions
try:
    from agents.rag_utils import ingest_pdf_to_faiss, load_index_and_meta, build_faiss_index, persist_index_and_meta, get_embedding_model
    print("\n[OK] RAG utils imported successfully")
except ImportError as e:
    print(f"\n[ERROR] Cannot import RAG utils: {e}")
    sys.exit(1)

# Build index
print("\n" + "="*80)
print("PROCESSING PDFS WITH CLASSIFICATION")
print("="*80)

output_dir = Path("data/pdf_index")

# Process each PDF with full classification
for i, pdf_path in enumerate(pdfs, 1):
    print(f"\n[{i}/{len(pdfs)}] Processing: {pdf_path.name}")
    try:
        # Sanitize filename for Windows paths (replace em dash and other problematic characters)
        safe_name = re.sub(r'[–—/\\:*?"<>|]', '-', pdf_path.stem)
        temp_dir = output_dir / f"temp_{safe_name}"
        
        # Use ingest_pdf_to_faiss which includes document classification
        ingest_pdf_to_faiss(
            pdf_path=str(pdf_path),
            out_dir=str(temp_dir),
            embed_model_name="all-MiniLM-L6-v2",
            chunk_size=800,
            overlap=100
        )
        print(f"  [OK] Processed successfully")
    except Exception as e:
        print(f"  [ERROR] {e}")
        import traceback
        traceback.print_exc()

# Merge all temporary indices into one
print("\n" + "="*80)
print("MERGING INDICES")
print("="*80)

temp_dirs = list(output_dir.glob("temp_*"))
if not temp_dirs:
    print("[ERROR] No temporary indices found to merge")
    sys.exit(1)

print(f"Found {len(temp_dirs)} temporary indices to merge")

# Load all chunks and metadata
all_texts = []
all_metas = []
for temp_dir in temp_dirs:
    try:
        index, meta = load_index_and_meta(str(temp_dir))
        texts = meta["texts"]
        metas = meta["metas"]
        all_texts.extend(texts)
        all_metas.extend(metas)
        print(f"  [OK] Loaded {len(texts)} chunks from {temp_dir.name}")
    except Exception as e:
        print(f"  [ERROR] Failed to load {temp_dir.name}: {e}")

print(f"[INFO] Total chunks: {len(all_texts)}")

# Build unified index
print("\n" + "="*80)
print("BUILDING MERGED INDEX")
print("="*80)

try:
    model = get_embedding_model("all-MiniLM-L6-v2")
    embeddings = model.encode(all_texts, convert_to_numpy=True, show_progress_bar=True)
    print(f"[INFO] Embeddings shape: {embeddings.shape}")
    
    unified_index = build_faiss_index(embeddings)
    print(f"[OK] FAISS index built: {len(all_texts)} vectors")
    
    # Save merged index
    persist_index_and_meta(unified_index, all_texts, all_metas, str(output_dir))
    print(f"[OK] Index saved to: {output_dir}/")
    
except Exception as e:
    print(f"[ERROR] Failed to build merged index: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Cleanup temporary directories
print("\n[INFO] Cleaning up temporary files...")
import shutil
for temp_dir in temp_dirs:
    try:
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"  [WARNING] Could not remove {temp_dir.name}: {e}")
print("[OK] Cleanup complete")

# Final summary
print("\n" + "="*80)
print("INDEX BUILD COMPLETE")
print("="*80)
print(f"\n[OK] Successfully indexed {len(all_texts)} chunks from {len(pdfs)} PDFs")
print(f"[OK] Index location: {output_dir}/")
print(f"\n[INFO] Now you can run:")
print(f"   python test_rag_quick.py")
print(f"   python app.py")
