# utils/pdf_classifier.py
# Auto-classify PDF documents using Mistral AI
import os
import re
from typing import Dict, Optional

try:
    from langchain_mistralai import ChatMistralAI
except ImportError:
    ChatMistralAI = None

class PDFDocumentClassifier:
    """Automatically classify PDF documents by type and extract metadata using Mistral AI"""
    
    def __init__(self):
        """Initialize classifier with Mistral AI"""
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY not found in environment")
        
        if ChatMistralAI is None:
            raise ImportError("langchain_mistralai not installed. Run: pip install langchain-mistralai")
        
        self.llm = ChatMistralAI(
            model="mistral-large-latest",
            temperature=0.1,
            mistral_api_key=api_key
        )
    
    def classify_document(self, filename: str, first_page_text: str) -> Dict[str, str]:
        """
        Auto-classify document type from filename and first page
        
        Returns:
        {
            "document_type": "methodology" | "rating_report" | "rating_scale" | "research_paper" | "financial_ratios",
            "agency": "S&P" | "Moody's" | "Fitch" | "FiinRatings" | None,
            "company": "Company Name" | None,
            "rating": "AAA" | "Aaa" | None,
            "year": 2024 | None,
            "language": "english" | "vietnamese"
        }
        """
        
        classification_prompt = f"""You are a financial document classifier. Analyze the filename and first page text to classify this document.

**Filename:** {filename}

**First Page Text (first 500 chars):**
{first_page_text[:500]}

Classify into ONE of these types:
1. **methodology** - Rating agency methodology documents (e.g., "S&P Corporate Rating Criteria")
2. **rating_report** - Actual rating reports for specific companies (e.g., "IFC Credit Rating Report")
3. **rating_scale** - Rating scale definitions (e.g., "S&P Ratings Definitions")
4. **research_paper** - Academic papers about credit rating (e.g., "CreditXAI Multi-Agent System")
5. **financial_ratios** - Definitions of financial ratios/metrics

Also extract:
- **agency**: S&P, Moody's, Fitch, FiinRatings, or null
- **company**: Company name if rating_report, or null
- **rating**: Credit rating if mentioned (AAA, AA, A, BBB, etc.)
- **year**: Publication year (from filename or text)
- **language**: english or vietnamese

Return ONLY valid JSON (no markdown):
{{
    "document_type": "...",
    "agency": "...",
    "company": null,
    "rating": null,
    "year": 2024,
    "language": "english"
}}
"""
        
        try:
            response = self.llm.invoke(classification_prompt)
            
            # Extract response content
            if hasattr(response, "content"):
                raw_text = response.content.strip()
            else:
                raw_text = str(response).strip()
            
            # Clean JSON
            if raw_text.startswith('```'):
                raw_text = re.sub(r'^```(?:json)?\n', '', raw_text)
                raw_text = re.sub(r'\n```$', '', raw_text)
            
            import json
            metadata = json.loads(raw_text)
            
            # Add filename for reference
            metadata['filename'] = filename
            
            return metadata
            
        except Exception as e:
            print(f"[WARNING] Classification failed for {filename}: {e}")
            # Fallback: Basic heuristics
            return self._fallback_classification(filename)
    
    def _fallback_classification(self, filename: str) -> Dict[str, Optional[str]]:
        """Fallback classification using filename patterns - works without API"""
        filename_lower = filename.lower()
        
        metadata = {
            "document_type": "methodology",  # Default for credit rating docs
            "agency": None,
            "company": None,
            "rating": None,
            "year": None,
            "language": "english",
            "filename": filename
        }
        
        # Detect agency (more patterns)
        if any(x in filename_lower for x in ['s&p', 'sp_', 'standard', 'sp global']):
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
        elif 'world bank' in filename_lower or 'worldbank' in filename_lower:
            metadata['agency'] = 'World Bank'
        
        # Detect document type (improved)
        if any(x in filename_lower for x in ['methodology', 'criteria', 'framework', 'approach']):
            metadata['document_type'] = 'methodology'
        elif any(x in filename_lower for x in ['definition', 'scale', 'ratings_def', 'rating scale']):
            metadata['document_type'] = 'rating_scale'
        elif any(x in filename_lower for x in ['ratio', 'metric', 'glossary', 'indicator']):
            metadata['document_type'] = 'financial_ratios'
        elif any(x in filename_lower for x in ['report', 'analysis', 'assessment']) and not any(x in filename_lower for x in ['methodology', 'criteria']):
            metadata['document_type'] = 'rating_report'
        elif any(x in filename_lower for x in ['guideline', 'guidelines', 'principles', 'standard']):
            metadata['document_type'] = 'methodology'
        elif any(x in filename_lower for x in ['toolkit', 'tool kit', 'manual', 'handbook']):
            metadata['document_type'] = 'methodology'
        
        # Extract year (improved patterns)
        year_match = re.search(r'\b(20\d{2})\b', filename)
        if year_match:
            metadata['year'] = int(year_match.group(1))
        
        # Detect language
        if any(x in filename_lower for x in ['viet', 'tieng', 'vnm', 'vietnamese']):
            metadata['language'] = 'vietnamese'
        
        # Special case: Corporate/Recovery/Group in name
        if 'corporate' in filename_lower:
            metadata['document_type'] = 'methodology'
            if 'recovery' not in filename_lower:
                metadata['sub_type'] = 'corporate'
        elif 'recovery' in filename_lower:
            metadata['document_type'] = 'methodology'
            metadata['sub_type'] = 'recovery'
        elif 'group' in filename_lower and 'rating' in filename_lower:
            metadata['document_type'] = 'methodology'
            metadata['sub_type'] = 'group'
        
        return metadata
