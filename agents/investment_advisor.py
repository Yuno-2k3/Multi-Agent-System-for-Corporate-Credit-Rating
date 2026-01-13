"""
Investment Advisory Agent
Provides investment recommendations based on credit ratings, SHAP analysis, and industry outlook
"""
from typing import Dict, Any, List
from .rag_utils import get_embedding_model, load_index_and_meta, retrieve
from .llm_utils import call_llm

class InvestmentAdvisor:
    """
    Provides multi-turn investment advisory conversations:
    - Should I invest? → Yes/No with rationale
    - Long-term or short-term? → Recommendation with time horizon
    - Future outlook? → Industry + company-specific forecasts
    """
    
    def __init__(self, 
                 industry_reports_index_dir: str = "pdf_index_industry",
                 investment_guidelines_index_dir: str = "pdf_index_investment"):
        """
        Args:
            industry_reports_index_dir: FAISS index with industry outlook PDFs
            investment_guidelines_index_dir: FAISS index with investment strategy PDFs
        """
        self.embed_model = get_embedding_model()
        
        # Load industry reports index (for outlook questions)
        try:
            self.industry_index, self.industry_meta = load_index_and_meta(industry_reports_index_dir)
            print(f"[OK] Loaded industry reports from {industry_reports_index_dir}")
        except Exception as e:
            print(f"[WARNING] Industry reports not available: {e}")
            self.industry_index = None
            self.industry_meta = None
        
        # Load investment guidelines index
        try:
            self.guidelines_index, self.guidelines_meta = load_index_and_meta(investment_guidelines_index_dir)
            print(f"[OK] Loaded investment guidelines from {investment_guidelines_index_dir}")
        except Exception as e:
            print(f"[WARNING] Investment guidelines not available: {e}")
            self.guidelines_index = None
            self.guidelines_meta = None
    
    def should_invest(self, 
                      company_name: str,
                      rating: str, 
                      pd: float,
                      financial_summary: str,
                      shap_summary: str,
                      risk_appetite: str = "moderate",
                      market_data: Dict[str, Any] = None,
                      shadow_mode_status: str = "N/A",
                      bra_risk_details: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Answer: "Should I invest in this company?"
        
        Args:
            company_name: Company name
            rating: Credit rating (AAA-D)
            pd: Probability of default
            financial_summary: Key financial metrics
            shap_summary: SHAP feature importance summary
            risk_appetite: conservative|moderate|aggressive
            shadow_mode_status: Status of shadow model flag
            bra_risk_details: detected quantitative/qualitative risks
        """
        # Investment decision logic based on rating and PD
        investment_grade = rating in ['AAA', 'AA', 'A', 'BBB']
        
        # Retrieve investment guidelines from RAG
        guidelines_context = ""
        if self.guidelines_index is not None:
            query = f"investment recommendation for {rating} rated company with PD {pd:.2%}"
            q_emb = self.embed_model.encode(query).astype("float32")
            contexts = retrieve(self.guidelines_index, self.guidelines_meta, q_emb, top_k=3, query_text=query)
            guidelines_context = "\n".join([c['text'] for c in contexts])
        
        # Prepare market context
        market_context = "Market data not available."
        if market_data:
            val = market_data.get("market_valuation", {})
            trends = market_data.get("market_trends", {})
            
            market_context = f"""
            Current Price: {val.get('current_price', 'N/A')} {val.get('currency', 'USD')}
            Analyst Target Mean: {val.get('target_mean_price', 'N/A')}
            Analyst Recommendation: {val.get('recommendation_key', 'N/A')}
            P/E Ratio (Trailing): {val.get('trailing_pe', 'N/A')}
            P/E Ratio (Forward): {val.get('forward_pe', 'N/A')}
            PEG Ratio: {val.get('peg_ratio', 'N/A')}
            Price/Book: {val.get('price_to_book', 'N/A')}
            5Y Price Change: {trends.get('price_change_pct', 'N/A')}%
            Volatility: {trends.get('volatility', 'N/A')}%
            """

        # Prepare Risk Header
        risk_header = ""
        is_high_risk = False
        
        if "URGENT" in shadow_mode_status or "REVIEW" in shadow_mode_status:
            is_high_risk = True
            risk_header += f"!!! CRITICAL WARNING: Shadow Model Flag triggered ({shadow_mode_status}) !!!\n"
        
        # Add BRA Risk Details
        if bra_risk_details:
             risk_header += "\nADDITIONAL RISK FACTORS (BRA AGENT):\n"
             for k, v in bra_risk_details.items():
                 risk_header += f"- {k}: {v}\n"
        


        # Build prompt for LLM
        prompt = f"""You are a senior investment advisor. Based on the credit analysis and market valuation below, provide a detailed investment recommendation.
        
{risk_header}

COMPANY: {company_name}
CREDIT RATING: {rating}
PROBABILITY OF DEFAULT: {pd:.2%}
RISK APPETITE: {risk_appetite}

FINANCIAL SUMMARY:
{financial_summary}

MARKET VALUATION & TRENDS:
{market_context}

KEY RISK FACTORS (SHAP):
{shap_summary}

INVESTMENT GUIDELINES CONTEXT:
{guidelines_context}

Provide your recommendation in this JSON format:
{{
    "recommendation": "YES|NO|CAUTION",
    "confidence": "HIGH|MEDIUM|LOW",
    "rationale": "2-3 sentences explaining the decision",
    "fair_value_analysis": "Assessment of whether the stock is Undervalued, Overvalued, or Fairly Valued based on P/E, PEG, and Targets.",
    "target_price_range": "Estimated target price range for 12 months (e.g., $150 - $170)",
    "upside_scenario": "Potential upside % and drivers (e.g., +15% if margins improve)",
    "downside_scenario": "Potential downside % and risks (e.g., -10% if recession hits)",
    "key_risks": ["risk1", "risk2", "risk3"],
    "key_strengths": ["strength1", "strength2"]
}}

Rules:
- If CRITICAL WARNING is present (Shadow Flag or BRA Risk) -> Recommendation MUST be 'NO' or 'CAUTION'. NEVER 'YES'.
- If PEG < 1 and Rating is Investment Grade -> Strong Buy candidate.
- If Price < Target Mean -> Potential Upside.
- If Rating is High Risk (CCC) -> NO/AVOID regardless of valuation.
"""
        
        response = call_llm(prompt, temperature=0.2)
        
        # Parse JSON response
        import json
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            result = json.loads(response[start:end])
            return result
        except:
            return {
                "recommendation": "CAUTION" if investment_grade else "NO",
                "confidence": "MEDIUM",
                "rationale": response[:300],
                "fair_value_analysis": "Analysis unavailable due to parsing error",
                "target_price_range": "N/A",
                "upside_scenario": "N/A",
                "downside_scenario": "N/A",
                "key_risks": ["Unable to parse detailed analysis"],
                "key_strengths": []
            }
    
    def time_horizon_recommendation(self,
                                    company_name: str,
                                    rating: str,
                                    industry_outlook: str,
                                    financial_trends: str) -> Dict[str, Any]:
        """
        Answer: "Should I invest long-term or short-term?"
        
        Returns:
            {
                "recommendation": "LONG_TERM" | "SHORT_TERM" | "AVOID",
                "time_frame": "3-5 years" | "6-18 months" | "N/A",
                "rationale": "...",
                "exit_conditions": [...]
            }
        """
        prompt = f"""You are an investment strategist. Recommend the appropriate investment time horizon.

COMPANY: {company_name}
CREDIT RATING: {rating}

INDUSTRY OUTLOOK:
{industry_outlook}

FINANCIAL TRENDS:
{financial_trends}

Provide time horizon recommendation in JSON:
{{
    "recommendation": "LONG_TERM|SHORT_TERM|AVOID",
    "time_frame": "3-5 years|6-18 months|N/A",
    "rationale": "Explain why this time horizon is suitable based on rating stability and industry trends",
    "exit_conditions": ["condition1 that would trigger exit", "condition2"]
}}

Guidelines:
- AAA/AA with stable industry → LONG_TERM (3-5 years)
- A/BBB with improving trends → LONG_TERM or SHORT_TERM depending on volatility
- BB/B with turnaround potential → SHORT_TERM (6-18 months) to capture upside
- CCC/D → AVOID
"""
        
        response = call_llm(prompt, temperature=0.2)
        
        import json
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            result = json.loads(response[start:end])
            return result
        except:
            return {
                "recommendation": "LONG_TERM" if rating in ['AAA', 'AA', 'A'] else "SHORT_TERM",
                "time_frame": "3-5 years" if rating in ['AAA', 'AA'] else "6-18 months",
                "rationale": response[:300],
                "exit_conditions": []
            }
    
    def future_outlook(self, 
                       company_name: str,
                       sic_code: str,
                       rating: str,
                       company_specific_info: str = "") -> Dict[str, Any]:
        """
        Answer: "What is the future outlook?"
        
        Strategy:
        1. If company-specific info exists → use it
        2. Otherwise → use SIC code to get industry outlook from RAG
        
        Returns:
            {
                "outlook": "POSITIVE|NEUTRAL|NEGATIVE",
                "time_horizon": "1-2 years",
                "key_drivers": [...],
                "industry_trends": "...",
                "company_specific_factors": "..."
            }
        """
        # Retrieve industry outlook from RAG
        industry_context = ""
        if self.industry_index is not None and sic_code:
            query = f"industry outlook forecast trends for SIC {sic_code}"
            q_emb = self.embed_model.encode(query).astype("float32")
            contexts = retrieve(self.industry_index, self.industry_meta, q_emb, top_k=5, query_text=query)
            industry_context = "\n".join([c['text'] for c in contexts[:3]])
        
        prompt = f"""You are an industry analyst providing a future outlook assessment.

COMPANY: {company_name}
SIC CODE: {sic_code}
CURRENT CREDIT RATING: {rating}

COMPANY-SPECIFIC INFORMATION:
{company_specific_info if company_specific_info else "Not available - use industry analysis"}

INDUSTRY TRENDS (from research reports):
{industry_context if industry_context else "Industry data not available"}

Provide future outlook in JSON:
{{
    "outlook": "POSITIVE|NEUTRAL|NEGATIVE",
    "time_horizon": "1-2 years",
    "confidence": "HIGH|MEDIUM|LOW",
    "key_drivers": ["driver1 affecting outlook", "driver2", "driver3"],
    "industry_trends": "Summary of industry trends affecting this sector",
    "company_specific_factors": "Company-specific strengths/weaknesses if known",
    "risks": ["risk1", "risk2"]
}}

Base your assessment on:
- Industry growth/decline trends
- Regulatory changes
- Competitive dynamics
- Credit rating trajectory (improving/stable/deteriorating)
"""
        
        response = call_llm(prompt, temperature=0.2)
        
        import json
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            result = json.loads(response[start:end])
            return result
        except:
            return {
                "outlook": "NEUTRAL",
                "time_horizon": "1-2 years",
                "confidence": "LOW",
                "key_drivers": [],
                "industry_trends": response[:300],
                "company_specific_factors": "Analysis unavailable",
                "risks": []
            }


def format_investment_response(recommendation: Dict[str, Any], 
                                response_type: str) -> str:
    """
    Format investment advisory response as markdown
    
    Args:
        recommendation: Dict from advisor methods
        response_type: "invest_decision" | "time_horizon" | "outlook"
    """
    if response_type == "invest_decision":
        decision = recommendation.get("recommendation", "CAUTION")
        confidence = recommendation.get("confidence", "MEDIUM")
        rationale = recommendation.get("rationale", "")
        fair_value = recommendation.get("fair_value_analysis", "N/A")
        target_range = recommendation.get("target_price_range", "N/A")
        upside = recommendation.get("upside_scenario", "N/A")
        downside = recommendation.get("downside_scenario", "N/A")
        risks = recommendation.get("key_risks", [])
        strengths = recommendation.get("key_strengths", [])
        
        icon = "✅" if decision == "YES" else "⚠️" if decision == "CAUTION" else "❌"
        
        response = f"""# Investment Recommendation: {icon} **{decision}**
        
**Confidence Level:** {confidence}

## 🎯 Valuation & Targets
- **Fair Value Analysis:** {fair_value}
- **Target Price Range (12M):** **{target_range}**
- **Upside Scenario:** 🚀 {upside}
- **Downside Scenario:** 🔻 {downside}

## 💡 Rationale
{rationale}

## Key Risks ⚠️
"""
        for risk in risks:
            response += f"- {risk}\n"
        
        response += "\n## Key Strengths ✓\n"
        for strength in strengths:
            response += f"- {strength}\n"
        
        return response
    
    elif response_type == "time_horizon":
        rec = recommendation.get("recommendation", "SHORT_TERM")
        time_frame = recommendation.get("time_frame", "N/A")
        rationale = recommendation.get("rationale", "")
        exit_conditions = recommendation.get("exit_conditions", [])
        
        response = f"""# Investment Time Horizon: **{rec}**

**Recommended Duration:** {time_frame}

## Strategy Rationale
{rationale}

## Exit Conditions 🚪
"""
        for condition in exit_conditions:
            response += f"- {condition}\n"
        
        return response
    
    elif response_type == "outlook":
        outlook = recommendation.get("outlook", "NEUTRAL")
        horizon = recommendation.get("time_horizon", "1-2 years")
        confidence = recommendation.get("confidence", "MEDIUM")
        drivers = recommendation.get("key_drivers", [])
        industry = recommendation.get("industry_trends", "")
        company = recommendation.get("company_specific_factors", "")
        risks = recommendation.get("risks", [])
        
        icon = "📈" if outlook == "POSITIVE" else "📊" if outlook == "NEUTRAL" else "📉"
        
        response = f"""# Future Outlook: {icon} **{outlook}**

**Time Horizon:** {horizon}  
**Confidence:** {confidence}

## Key Drivers
"""
        for driver in drivers:
            response += f"- {driver}\n"
        
        response += f"\n## Industry Trends\n{industry}\n"
        response += f"\n## Company-Specific Factors\n{company}\n"
        response += "\n## Risks to Monitor\n"
        for risk in risks:
            response += f"- {risk}\n"
        
        return response
    
    return str(recommendation)
