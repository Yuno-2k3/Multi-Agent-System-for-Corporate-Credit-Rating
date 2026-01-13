# utils/unstructured_parser.py
# Parse unstructured financial text and calculate ratios
import re
import os
from typing import Dict, Optional, Any

try:
    from langchain_mistralai import ChatMistralAI
except:
    ChatMistralAI = None

class UnstructuredFinancialParser:
    """Parse natural language financial descriptions into structured ratios"""
    
    def __init__(self, use_llm: bool = True):
        """Initialize parser with Mistral AI or regex fallback
        
        Args:
            use_llm: If True, use Mistral AI for extraction. If False, use regex-based extraction.
        """
        self.use_llm = use_llm
        self.llm = None
        
        if use_llm:
            api_key = os.getenv("MISTRAL_API_KEY")
            if not api_key:
                print("⚠️ MISTRAL_API_KEY not found - falling back to regex-based extraction")
                self.use_llm = False
            elif ChatMistralAI is None:
                print("⚠️ langchain_mistralai not installed - falling back to regex-based extraction")
                self.use_llm = False
            else:
                try:
                    self.llm = ChatMistralAI(
                        model="mistral-small-latest",
                        temperature=0.1,
                        mistral_api_key=api_key,
                        timeout=60
                    )
                    print("✅ Using Mistral AI for financial data extraction")
                except Exception as e:
                    print(f"⚠️ Failed to initialize Mistral AI: {e} - falling back to regex")
                    self.use_llm = False
    
    def parse_unstructured_text(self, text: str) -> Dict[str, Any]:
        """
        Parse unstructured financial text into structured ratios
        
        Examples:
        - "Vinamilk có doanh thu 50 tỷ, lợi nhuận ròng 10 tỷ, nợ 5 tỷ, tài sản 30 tỷ"
        - "Company A: Revenue $100M, EBIT $20M, Total Assets $50M, Current Assets $25M"
        - "The company has strong profitability with gross margin of 40%, operating expenses of $10M"
        
        Returns:
        {
            "raw_financials": {...},  # Extracted numbers
            "calculated_ratios": {...},  # Computed ratios
            "confidence": 0.85,  # Extraction confidence
            "missing_ratios": [...]  # Ratios that couldn't be calculated
        }
        """
        
        # Step 1: Extract raw financial numbers using LLM
        extraction_prompt = f"""You are a financial data extraction expert. Extract ALL financial numbers from the text below.

Text: {text}

Extract and structure the following (if mentioned):
- Company Name
- Ticker Symbol / Mã chứng khoán
- Revenue / Sales / Doanh thu
- Cost of Goods Sold (COGS) / Giá vốn hàng bán
- Gross Profit / Lợi nhuận gộp
- Operating Income / EBIT / Lợi nhuận hoạt động
- EBITDA
- Pre-Tax Income / Lợi nhuận trước thuế
- Net Income / Lợi nhuận ròng
- Total Assets / Tổng tài sản
- Current Assets / Tài sản ngắn hạn
- Total Liabilities / Nợ phải trả
- Current Liabilities / Nợ ngắn hạn
- Long-term Debt / Nợ dài hạn
- Equity / Vốn chủ sở hữu
- Cash / Tiền mặt
- Inventory / Hàng tồn kho
- Accounts Receivable / Khoản phải thu
- Operating Cash Flow / Dòng tiền hoạt động
- Free Cash Flow / Dòng tiền tự do
- Shares Outstanding / Số cổ phiếu lưu hành

Return ONLY a JSON object (no markdown, no explanation):
{{
    "company_name": "...",
    "ticker": "...",
    "revenue": 50000000000,
    "cogs": null,
    "gross_profit": null,
    "operating_income": null,
    "ebitda": null,
    "pretax_income": null,
    "net_income": 10000000000,
    "total_assets": 30000000000,
    "current_assets": null,
    "total_liabilities": 5000000000,
    "current_liabilities": null,
    "long_term_debt": null,
    "equity": null,
    "cash": null,
    "inventory": null,
    "receivables": null,
    "operating_cash_flow": null,
    "free_cash_flow": null,
    "shares_outstanding": null,
    "currency": "VND"
}}

Use null for missing values. Convert all numbers to numeric (no text like "10 tỷ" → 10000000000).
If unit is "tỷ" (billion VND), multiply by 1,000,000,000.
If unit is "triệu" (million VND), multiply by 1,000,000.
If unit is "M" (million), multiply by 1,000,000.
If unit is "B" (billion), multiply by 1,000,000,000.
"""
        
        try:
            if self.use_llm and self.llm:
                # Use Mistral AI
                response = self.llm.invoke(extraction_prompt)
                raw_text = response.content if hasattr(response, 'content') else str(response)
                raw_text = raw_text.strip()
            else:
                # Use regex fallback
                print("ℹ️ Using regex-based extraction (offline mode)")
                raw_financials = self._regex_extract_financials(text)
                calculated_ratios = self._calculate_ratios(raw_financials)
                missing_ratios = self._identify_missing_ratios(calculated_ratios)
                confidence = self._calculate_confidence(calculated_ratios) * 0.7  # Lower confidence for regex
                
                return {
                    "raw_financials": raw_financials,
                    "calculated_ratios": calculated_ratios,
                    "confidence": confidence,
                    "missing_ratios": missing_ratios,
                    "extraction_method": "regex"
                }
            
            # Clean JSON (remove markdown code blocks if present)
            if raw_text.startswith('```'):
                raw_text = re.sub(r'^```(?:json)?\n', '', raw_text)
                raw_text = re.sub(r'\n```$', '', raw_text)
            
            import json
            raw_financials = json.loads(raw_text)
            
            # Success - calculate ratios and return
            calculated_ratios = self._calculate_ratios(raw_financials)
            missing_ratios = self._identify_missing_ratios(calculated_ratios)
            confidence = self._calculate_confidence(calculated_ratios)
            
            return {
                "raw_financials": raw_financials,
                "calculated_ratios": calculated_ratios,
                "confidence": confidence,
                "missing_ratios": missing_ratios,
                "extraction_method": "llm"
            }
            
        except Exception as e:
            print(f"⚠️ LLM extraction failed: {e}, falling back to regex")
            # Fallback to regex on LLM failure
            raw_financials = self._regex_extract_financials(text)
            calculated_ratios = self._calculate_ratios(raw_financials)
            missing_ratios = self._identify_missing_ratios(calculated_ratios)
            confidence = self._calculate_confidence(calculated_ratios) * 0.5
            
            return {
                "raw_financials": raw_financials,
                "calculated_ratios": calculated_ratios,
                "confidence": confidence,
                "missing_ratios": missing_ratios,
                "extraction_method": "regex_fallback",
                "error": str(e)
            }
    
    def _regex_extract_financials(self, text: str) -> Dict[str, Any]:
        """Simple regex-based extraction as fallback when LLM unavailable"""
        result = {
            "company_name": None,
            "ticker": None,
            "revenue": None,
            "net_income": None,
            "total_assets": None,
            "total_liabilities": None,
            "equity": None,
            "cash": None,
            "currency": "VND"
        }
        
        # Try to extract company name
        company_patterns = [
            r'(?:công ty|company)\s+([A-Za-zÀ-ỹ\s]+?)(?:\s+có|\s+has|:|,)',
            r'^([A-Za-zÀ-ỹ\s]+?)(?:\s+có|\s+has):'
        ]
        for pattern in company_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                result['company_name'] = match.group(1).strip()
                break
        
        # Extract numbers with units
        # Pattern: number + unit (tỷ, triệu, M, B, billion, million)
        number_patterns = [
            (r'(?:doanh thu|revenue|sales)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'revenue'),
            (r'(?:lợi nhuận ròng|net income|net profit)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'net_income'),
            (r'(?:tổng tài sản|total assets)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'total_assets'),
            (r'(?:nợ phải trả|total liabilities|debt)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'total_liabilities'),
            (r'(?:vốn chủ sở hữu|equity|shareholders equity)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'equity'),
            (r'(?:tiền mặt|cash)[^\d]*?([\d,.]+)\s*(tỷ|triệu|billion|million|B|M)', 'cash'),
        ]
        
        for pattern, field in number_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                num_str = match.group(1).replace(',', '.') if ',' in match.group(1) else match.group(1)
                try:
                    value = float(num_str)
                    unit = match.group(2).lower()
                    
                    # Convert to base currency
                    if unit in ['tỷ', 'billion', 'b']:
                        value *= 1_000_000_000
                    elif unit in ['triệu', 'million', 'm']:
                        value *= 1_000_000
                    
                    result[field] = value
                except ValueError:
                    pass
        
        return result
    
    def _calculate_ratios(self, raw: Dict[str, Any]) -> Dict[str, float]:
        """Calculate financial ratios from raw numbers"""
        ratios = {}
        
        # Helper function for safe division
        def safe_divide(numerator, denominator, default=None):
            if numerator is not None and denominator is not None and denominator != 0:
                return numerator / denominator
            return default
        
        # Extract company name
        if raw.get("company_name"):
            ratios["Company Name"] = raw["company_name"]
        if raw.get("ticker"):
            ratios["Ticker"] = raw["ticker"]
        
        # Liquidity Ratios
        ratios["Current Ratio"] = safe_divide(
            raw.get("current_assets"), 
            raw.get("current_liabilities")
        )
        
        # Calculate Quick Assets (Current Assets - Inventory)
        quick_assets = None
        if raw.get("current_assets") and raw.get("inventory"):
            quick_assets = raw["current_assets"] - raw["inventory"]
        
        ratios["Quick Ratio"] = safe_divide(
            quick_assets,
            raw.get("current_liabilities")
        )
        
        ratios["Cash Ratio"] = safe_divide(
            raw.get("cash"),
            raw.get("current_liabilities")
        )
        
        # Leverage Ratios
        ratios["Debt/Equity Ratio"] = safe_divide(
            raw.get("total_liabilities"),
            raw.get("equity")
        )
        
        # Calculate Capital (Debt + Equity)
        capital = None
        if raw.get("long_term_debt") and raw.get("equity"):
            capital = raw["long_term_debt"] + raw["equity"]
        
        ratios["Long-term Debt / Capital"] = safe_divide(
            raw.get("long_term_debt"),
            capital
        )
        
        ratios["Debt Ratio"] = safe_divide(
            raw.get("total_liabilities"),
            raw.get("total_assets")
        )
        
        # Profitability Ratios (Margins in %)
        revenue = raw.get("revenue")
        
        ratios["Gross Margin"] = safe_divide(
            raw.get("gross_profit"),
            revenue
        ) * 100 if safe_divide(raw.get("gross_profit"), revenue) else None
        
        ratios["Operating Margin"] = safe_divide(
            raw.get("operating_income"),
            revenue
        ) * 100 if safe_divide(raw.get("operating_income"), revenue) else None
        
        ratios["EBIT Margin"] = safe_divide(
            raw.get("operating_income"),  # EBIT ≈ Operating Income
            revenue
        ) * 100 if safe_divide(raw.get("operating_income"), revenue) else None
        
        ratios["EBITDA Margin"] = safe_divide(
            raw.get("ebitda"),
            revenue
        ) * 100 if safe_divide(raw.get("ebitda"), revenue) else None
        
        ratios["Pre-Tax Profit Margin"] = safe_divide(
            raw.get("pretax_income"),
            revenue
        ) * 100 if safe_divide(raw.get("pretax_income"), revenue) else None
        
        ratios["Net Profit Margin"] = safe_divide(
            raw.get("net_income"),
            revenue
        ) * 100 if safe_divide(raw.get("net_income"), revenue) else None
        
        # Efficiency Ratios
        ratios["Asset Turnover"] = safe_divide(
            revenue,
            raw.get("total_assets")
        )
        
        # Return Ratios (%)
        ratios["ROE - Return On Equity"] = safe_divide(
            raw.get("net_income"),
            raw.get("equity")
        ) * 100 if safe_divide(raw.get("net_income"), raw.get("equity")) else None
        
        ratios["ROA - Return On Assets"] = safe_divide(
            raw.get("net_income"),
            raw.get("total_assets")
        ) * 100 if safe_divide(raw.get("net_income"), raw.get("total_assets")) else None
        
        # Note: ROTE (Return on Tangible Equity) and ROI need more data
        # Will be filled with defaults if missing
        
        # Cash Flow Ratios (per share)
        shares = raw.get("shares_outstanding")
        
        ratios["Operating Cash Flow Per Share"] = safe_divide(
            raw.get("operating_cash_flow"),
            shares
        )
        
        ratios["Free Cash Flow Per Share"] = safe_divide(
            raw.get("free_cash_flow"),
            shares
        )
        
        # Cash Flow to Debt
        ratios["Cash Flow to Debt"] = safe_divide(
            raw.get("operating_cash_flow"),
            raw.get("total_liabilities")
        )
        
        # Remove None values
        return {k: v for k, v in ratios.items() if v is not None}
    
    def _identify_missing_ratios(self, calculated: Dict[str, Any]) -> list:
        """Identify which ratios are missing"""
        required_ratios = [
            "Current Ratio",
            "Long-term Debt / Capital",
            "Debt/Equity Ratio",
            "Gross Margin",
            "Operating Margin",
            "EBIT Margin",
            "EBITDA Margin",
            "Pre-Tax Profit Margin",
            "Net Profit Margin",
            "Asset Turnover",
            "ROE - Return On Equity",
            "Return On Tangible Equity",
            "ROA - Return On Assets",
            "ROI - Return On Investment",
            "Operating Cash Flow Per Share",
            "Free Cash Flow Per Share"
        ]
        
        missing = [ratio for ratio in required_ratios if ratio not in calculated or calculated[ratio] is None]
        return missing
    
    def _calculate_confidence(self, calculated: Dict[str, Any]) -> float:
        """Calculate confidence score based on available ratios"""
        required_count = 16  # 17 ratios - 1 (Company Name)
        available_count = len([k for k in calculated.keys() if k != "Company Name" and calculated[k] is not None])
        
        confidence = available_count / required_count
        return round(confidence, 2)
    
    def parse_and_format(self, text: str) -> Dict[str, Any]:
        """
        Parse unstructured text and format for model input
        
        Returns dict ready for FeatureMapper.fill_missing_with_defaults()
        """
        result = self.parse_unstructured_text(text)
        
        if "error" in result:
            return result
        
        # Format calculated ratios
        formatted = result["calculated_ratios"].copy()
        
        # Add metadata
        formatted["_metadata"] = {
            "raw_financials": result["raw_financials"],
            "confidence": result["confidence"],
            "missing_ratios": result["missing_ratios"],
            "source": "unstructured_text"
        }
        
        return formatted
