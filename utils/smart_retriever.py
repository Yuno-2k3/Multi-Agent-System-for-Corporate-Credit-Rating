# utils/smart_retriever.py
# Smart retrieval with document type reranking
from typing import List, Dict, Any
import numpy as np

class SmartRetriever:
    """Intelligent document retrieval with type-aware reranking"""
    
    # Document type priorities (higher = more important)
    PRIORITY_WEIGHTS = {
        "rating_report": 1.5,      # Highest for company-specific queries
        "methodology": 1.3,        # High for "how to" questions
        "rating_scale": 1.3,       # High for definition questions
        "financial_ratios": 1.4,   # High for ratio definition queries
        "research_paper": 1.0      # Base priority
    }
    
    # Agency credibility weights
    AGENCY_WEIGHTS = {
        "S&P": 1.2,
        "Moody's": 1.2,
        "Fitch": 1.15,
        "FiinRatings": 1.1,
        None: 1.0
    }
    
    @staticmethod
    def rerank_results(
        results: List[Dict[str, Any]], 
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Rerank search results based on:
        1. Semantic similarity score (from FAISS)
        2. Document type priority (context-aware)
        3. Agency credibility
        4. Recency (year)
        
        Args:
            results: List of {text, meta, score} dicts from FAISS
            query: User's query
            top_k: Number of results to return
        
        Returns:
            Reranked results
        """
        
        if not results:
            return []
        
        # Step 1: Detect query intent
        query_lower = query.lower()
        
        # Intent detection
        is_company_query = any(word in query_lower for word in [
            'company', 'corporation', 'ifc', 'vinamilk', 'masan', 
            'công ty', 'doanh nghiệp'
        ])
        
        is_definition_query = any(word in query_lower for word in [
            'what is', 'define', 'definition', 'meaning', 'là gì', 
            'định nghĩa', 'giải thích'
        ])
        
        is_ratio_query = any(word in query_lower for word in [
            'ratio', 'margin', 'roe', 'roa', 'current ratio', 'debt',
            'tỷ suất', 'chỉ số', 'tỷ lệ'
        ])
        
        is_methodology_query = any(word in query_lower for word in [
            'how', 'methodology', 'criteria', 'process', 'calculate',
            'phương pháp', 'tiêu chí', 'cách tính'
        ])
        
        # Step 2: Adjust priorities based on query intent
        priority_multipliers = {}
        
        if is_company_query:
            priority_multipliers['rating_report'] = 2.0  # Boost company reports
            priority_multipliers['methodology'] = 0.7   # Lower methodology
        elif is_definition_query:
            priority_multipliers['rating_scale'] = 1.8
            priority_multipliers['financial_ratios'] = 1.8
            priority_multipliers['rating_report'] = 0.6
        elif is_ratio_query:
            priority_multipliers['financial_ratios'] = 2.0
            priority_multipliers['methodology'] = 1.2
            priority_multipliers['rating_report'] = 0.5
        elif is_methodology_query:
            priority_multipliers['methodology'] = 1.8
            priority_multipliers['research_paper'] = 1.3
        
        # Step 3: Calculate hybrid scores
        scored_results = []
        
        for result in results:
            meta = result.get('meta', {})
            semantic_score = result.get('score', 0.5)  # FAISS similarity
            
            # Get document type
            doc_type = meta.get('document_type', 'research_paper')
            
            # Base priority weight
            type_weight = SmartRetriever.PRIORITY_WEIGHTS.get(doc_type, 1.0)
            
            # Apply query-specific multiplier
            if doc_type in priority_multipliers:
                type_weight *= priority_multipliers[doc_type]
            
            # Agency credibility boost
            agency = meta.get('agency')
            agency_weight = SmartRetriever.AGENCY_WEIGHTS.get(agency, 1.0)
            
            # Recency boost (favor newer documents)
            year = meta.get('year')
            recency_weight = 1.0
            if year:
                years_old = 2025 - year
                recency_weight = max(0.8, 1.0 - (years_old * 0.05))  # 5% decay per year
            
            # Hybrid score = semantic × type × agency × recency
            hybrid_score = semantic_score * type_weight * agency_weight * recency_weight
            
            scored_results.append({
                **result,
                'hybrid_score': hybrid_score,
                '_debug': {
                    'semantic': semantic_score,
                    'type_weight': type_weight,
                    'agency_weight': agency_weight,
                    'recency_weight': recency_weight
                }
            })
        
        # Step 4: Sort by hybrid score
        scored_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        # Step 5: Return top-k
        return scored_results[:top_k]
    
    @staticmethod
    def format_results_for_llm(results: List[Dict[str, Any]]) -> str:
        """Format reranked results for LLM context"""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            text = result.get('text', '')
            meta = result.get('meta', {})
            
            # Build source citation
            source_parts = []
            if meta.get('source'):
                source_parts.append(meta['source'])
            if meta.get('agency'):
                source_parts.append(f"({meta['agency']})")
            if meta.get('year'):
                source_parts.append(f"[{meta['year']}]")
            
            source_str = " ".join(source_parts) if source_parts else "Unknown Source"
            
            # Add document type badge
            doc_type = meta.get('document_type', 'document')
            type_badge = f"[{doc_type.upper()}]"
            
            context_parts.append(f"**Source {i}:** {type_badge} {source_str}\n{text}\n")
        
        return "\n---\n".join(context_parts)
