"""
Conversation Manager for Multi-Turn Investment Advisory
Tracks conversation history and context across multiple queries
"""
from typing import Dict, Any, List, Optional
import json
from datetime import datetime

class ConversationContext:
    """
    Stores context from credit rating analysis for investment advisory questions
    """
    def __init__(self):
        self.company_name: str = ""
        self.rating: str = ""
        self.pd: float = 0.0
        self.rating_probs: List[float] = []
        self.shap_values: Dict[str, Any] = {}
        self.financial_features: Dict[str, Any] = {}
        self.industry_context: Dict[str, Any] = {}
        self.timestamp: str = ""
        self.pdf_context: Dict[str, Any] = {}  # Thông tin ngành, benchmark, guideline từ PDF
        self.pdf_chunks: List[str] = []        # Các đoạn chunk quan trọng từ PDF
        # 🔥 NEW: Store BRA and Shadow Mode data
        self.bra_risk_details: Dict[str, Any] = {}
        self.shadow_mode_status: str = "N/A"
        
    def from_agent_state(self, state: Dict[str, Any]) -> 'ConversationContext':
        """Populate from graph agent state"""
        self.company_name = state.get("company_name", "")
        quant_result = state.get("quantitative_result", {})
        self.rating = quant_result.get("predicted_rating", "")
        self.pd = quant_result.get("pd", 0.0)
        self.rating_probs = quant_result.get("rating_probs", [])
        self.shap_values = state.get("shap_values", {})
        self.financial_features = state.get("quantitative_features", {})
        self.industry_context = state.get("industry_context", {})
        self.timestamp = datetime.now().isoformat()
        # Nếu có thông tin PDF context trong state, lấy luôn
        self.pdf_context = state.get("pdf_context", {})
        self.pdf_chunks = state.get("pdf_chunks", [])
        
        # 🔥 NEW: Populate BRA and Shadow Mode data
        self.bra_risk_details = state.get("bra_risk_details", {})
        # Check both state root and quantitative_result for shadow flag
        self.shadow_mode_status = state.get("shadow_mode_status") or quant_result.get("shadow_model", {}).get("flag", "N/A")
        
        return self
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict"""
        return {
            "company_name": self.company_name,
            "rating": self.rating,
            "pd": self.pd,
            "rating_probs": self.rating_probs,
            "shap_values": self.shap_values,
            "financial_features": self.financial_features,
            "industry_context": self.industry_context,
            "timestamp": self.timestamp,
            "pdf_context": self.pdf_context,
            "pdf_chunks": self.pdf_chunks,
            "bra_risk_details": self.bra_risk_details,
            "shadow_mode_status": self.shadow_mode_status
        }

    def update_pdf_context(self, pdf_info: Dict[str, Any], pdf_chunks: List[str]) -> None:
        """Cập nhật thông tin PDF context cho công ty/ngành"""
        self.pdf_context = pdf_info
        self.pdf_chunks = pdf_chunks
    
    def is_valid(self) -> bool:
        """Check if context has required data for investment advisory"""
        return bool(self.company_name and self.rating and self.pd > 0)


class ConversationManager:
    """
    Manages multi-turn investment advisory conversations
    
    Usage:
        manager = ConversationManager()
        
        # After credit rating analysis
        manager.store_analysis_context(agent_state)
        
        # For follow-up questions
        if manager.has_context():
            context = manager.get_context()
            # Use context.rating, context.pd, etc.
    """
    
    def __init__(self):
        self._contexts: Dict[str, ConversationContext] = {}  # company_name -> context
        self._current_company: Optional[str] = None
    
    def store_analysis_context(self, state: Dict[str, Any]) -> None:
        """
        Store context after credit rating analysis
        Args:
            state: AgentState dict from graph execution
        """
        context = ConversationContext().from_agent_state(state)
        if context.is_valid():
            self._contexts[context.company_name] = context
            self._current_company = context.company_name
            print(f"[ConversationManager] Stored context for {context.company_name} (Rating: {context.rating}, PD: {context.pd:.2%})")
        else:
            print(f"[ConversationManager] Warning: Invalid context, not stored")

    def update_pdf_for_company(self, company_name: str, pdf_info: Dict[str, Any], pdf_chunks: List[str]) -> None:
        """
        Cập nhật thông tin PDF context cho một công ty đã lưu
        Args:
            company_name: tên công ty
            pdf_info: dict thông tin ngành, benchmark, guideline...
            pdf_chunks: các đoạn chunk quan trọng từ PDF
        """
        context = self._contexts.get(company_name)
        if context:
            context.update_pdf_context(pdf_info, pdf_chunks)
            print(f"[ConversationManager] Updated PDF context for {company_name}")
        else:
            print(f"[ConversationManager] Warning: No context for {company_name} to update PDF info")
    
    def has_context(self, company_name: Optional[str] = None) -> bool:
        """
        Check if context exists for company (or current company)
        Supports case-insensitive matching.
        """
        target = company_name or self._current_company
        if not target:
            return False
            
        # 1. Exact match
        if target in self._contexts:
            return True
            
        # 2. Case-insensitive match
        target_lower = target.lower()
        for stored_name in self._contexts.keys():
            if stored_name.lower() == target_lower:
                return True
            # Partial match (e.g. "Apple" matches "Apple Inc")
            if target_lower in stored_name.lower() or stored_name.lower() in target_lower:
                return True
                
        return False
    
    def get_context(self, company_name: Optional[str] = None) -> Optional[ConversationContext]:
        """
        Retrieve context for company (or current company)
        Supports case-insensitive matching.
        """
        target = company_name or self._current_company
        if not target:
            return None
            
        # 1. Exact match
        if target in self._contexts:
            return self._contexts[target]
            
        # 2. Case-insensitive match
        target_lower = target.lower()
        # Prefer exact case match first
        for stored_name, ctx in self._contexts.items():
            if stored_name.lower() == target_lower:
                return ctx
        
        # Then partial match
        for stored_name, ctx in self._contexts.items():
             if target_lower in stored_name.lower() or stored_name.lower() in target_lower:
                return ctx
                
        return None
    
    def set_current_company(self, company_name: str) -> None:
        """Switch context to different company"""
        if company_name in self._contexts:
            self._current_company = company_name
            print(f"[ConversationManager] Switched to {company_name}")
        else:
            print(f"[ConversationManager] Warning: No context for {company_name}")
    
    def clear_context(self, company_name: Optional[str] = None) -> None:
        """
        Clear context for company (or all)
        
        Args:
            company_name: Optional specific company, otherwise clears all
        """
        if company_name:
            if company_name in self._contexts:
                del self._contexts[company_name]
                if self._current_company == company_name:
                    self._current_company = None
                print(f"[ConversationManager] Cleared context for {company_name}")
        else:
            self._contexts.clear()
            self._current_company = None
            print(f"[ConversationManager] Cleared all contexts")
    
    def list_companies(self) -> List[str]:
        """Get list of companies with stored context"""
        return list(self._contexts.keys())
    
    def get_summary(self) -> str:
        """Get summary of stored contexts"""
        if not self._contexts:
            return "No conversation contexts stored"
        
        summary = f"Stored contexts ({len(self._contexts)}):\n"
        for company, ctx in self._contexts.items():
            marker = " [CURRENT]" if company == self._current_company else ""
            summary += f"- {company}: {ctx.rating} (PD {ctx.pd:.2%}) @ {ctx.timestamp[:19]}{marker}\n"
        
        return summary


# Global singleton instance
_conversation_manager = ConversationManager()

def get_conversation_manager() -> ConversationManager:
    """Get global conversation manager instance"""
    return _conversation_manager
