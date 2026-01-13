"""
Build FAISS indexes for investment advisory PDFs
Run this after adding industry reports and investment guideline PDFs
"""
import sys
import re
import shutil
from pathlib import Path

# Add project root
project_root = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(project_root))

print("=" * 80)
print("BUILDING FAISS INDEXES FOR INVESTMENT ADVISORY")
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
    ("data/PDF/industry_reports", "data/pdf_index_industry", "Industry Reports"),
    ("data/PDF/investment_guidelines", "data/pdf_index_investment", "Investment Guidelines"),
    ("data/PDF/macro_outlook", "data/pdf_index_macro", "Macro Outlook"),
]

CHUNK_SIZE = 800
OVERLAP = 100
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def build_index_for_directory(pdf_dir_str: str, output_dir_str: str, label: str):
    """Build FAISS index from all PDFs in a directory"""
    pdf_dir = Path(pdf_dir_str)
    output_dir = Path(output_dir_str)
    
    if not pdf_dir.exists():
        print(f"\n⚠️ Directory not found: {pdf_dir}")
        return False
    
    pdfs = list(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"\n⚠️ No PDFs found in {pdf_dir}")
        return False
    
    print(f"\n{'='*80}")
    print(f"PROCESSING: {label}")
    print(f"{'='*80}")
    print(f"✅ Found {len(pdfs)} PDF files:")
    for pdf in pdfs:
        size_mb = pdf.stat().st_size / (1024 * 1024)
        print(f"   - {pdf.name} ({size_mb:.2f} MB)")
    
    # Process each PDF
    temp_dirs = []
    for i, pdf_path in enumerate(pdfs, 1):
        print(f"\n[{i}/{len(pdfs)}] Processing: {pdf_path.name}")
        try:
            # Sanitize filename for Windows paths
            safe_name = re.sub(r'[–—/\\:*?"<>|]', '-', pdf_path.stem)
            temp_dir = output_dir / f"temp_{safe_name}"
            temp_dirs.append(temp_dir)
            
            # Extract and chunk PDF with classification
            ingest_pdf_to_faiss(
                pdf_path=str(pdf_path),
                out_dir=str(temp_dir),
                embed_model_name=EMBED_MODEL_NAME,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP
            )
            print(f"  ✅ Processed successfully")
        except Exception as e:
            print(f"  ❌ ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    if not temp_dirs:
        print(f"\n❌ No temporary indices created for {label}")
        return False
    
    # Merge all temporary indices
    print(f"\n{'='*80}")
    print(f"MERGING INDICES: {label}")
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
            print(f"  ✅ Loaded {len(texts)} chunks from {temp_dir.name}")
        except Exception as e:
            print(f"  ⚠️ Failed to load {temp_dir.name}: {e}")
    
    if not all_texts:
        print(f"\n❌ No chunks collected for {label}")
        return False
    
    print(f"\n[INFO] Total chunks: {len(all_texts)}")
    
    # Build unified index
    print(f"\n[INFO] Building merged FAISS index...")
    try:
        model = get_embedding_model(EMBED_MODEL_NAME)
        embeddings = model.encode(all_texts, convert_to_numpy=True, show_progress_bar=True)
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        
        unified_index = build_faiss_index(embeddings)
        print(f"[OK] FAISS index built: {len(all_texts)} vectors")
        
        # Save merged index
        persist_index_and_meta(unified_index, all_texts, all_metas, str(output_dir))
        print(f"✅ Index saved to: {output_dir}/")
        
    except Exception as e:
        print(f"❌ Failed to build merged index: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Cleanup temporary directories
    print(f"\n[INFO] Cleaning up temporary files...")
    for temp_dir in temp_dirs:
        try:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"  ⚠️ Could not remove {temp_dir.name}: {e}")
    print("[OK] Cleanup complete")
    
    return True


def main():
    print("\n[INFO] Starting index build process...")
    print(f"[INFO] Chunk size: {CHUNK_SIZE}, Overlap: {OVERLAP}")
    print(f"[INFO] Embedding model: {EMBED_MODEL_NAME}")
    
    results = {}
    
    for pdf_dir, output_dir, label in PDF_DIRECTORIES:
        success = build_index_for_directory(pdf_dir, output_dir, label)
        results[label] = success
    
    # Final summary
    print("\n" + "=" * 80)
    print("INDEX BUILD SUMMARY")
    print("=" * 80)
    
    for label, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{status}: {label}")
    
    successful_count = sum(results.values())
    total_count = len(results)
    
    print(f"\n[INFO] Built {successful_count}/{total_count} indexes successfully")
    
    if successful_count > 0:
        print("\n✅ Ready to test investment advisory!")
        print("\nNext steps:")
        print("   python test_investment_conversation.py")
    else:
        print("\n⚠️ No indexes built. Please add PDFs to directories and try again.")

if __name__ == "__main__":
    main()
